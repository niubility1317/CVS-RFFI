"""Freeze full seven-view predictions for both scratch fusion restorers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import importlib
import multiprocessing
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time
from time import monotonic

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.dura_real_gain_crossfit_screen import _select_channel_code
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, as_complex
from experiments.pamf_lora_main.dura_real_gain_packet_batches import packet_batches
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_lora_main.dura_real_gain_scratch_train import RUNS as TRAIN

RUNS = {'lora': '20261129-phase1-lora-scratchformal-s2026114785-r01',
        'wisig': '20261129-phase1-wisig-scratchformal-s2026114793-r01'}
SEEDS = {'lora': 2026114761, 'wisig': 2026114777}
VIEWS = ('clean', 'practical_high', 'practical_mid', 'practical_low_suburban',
         'practical_high_urban', 'practical_mid_urban', 'practical_low_urban')
WISIG_COUNT, WISIG_BATCH, WISIG_WORKERS = 168000, 128, 3


def validate_training_proof(proof, dataset):
    if dataset not in RUNS:
        raise ValueError('Unknown dataset')
    expected = dict(status='SOURCE_FROZEN', dataset=dataset, seed=SEEDS[dataset],
                    updates=3000, V_reads=0, target_reads=0)
    if dataset == 'lora':
        expected.update(U_truth_reads=0, exact_action_reads=0, F_frozen=True)
    else:
        expected.update(F_reads=0, TX_reads=0, pseudo_labels=0)
    if any(proof.get(key) != value for key, value in expected.items()):
        raise ValueError('Incomplete or unauthorized source-training proof')


def restore_lora(model, raw):
    scale = packet_scale(raw)
    return model(raw / scale) * scale


def prefer_release_imports(release_root):
    """Keep spawned workers' main module ahead of historical package roots."""
    sys.path.insert(0, str(Path(release_root).resolve()))


def lora_formal_batches(pool, raw, scene, rx):
    from experiments.pamf_lora_main.w24_native_full_channel import channel_job

    render = None if scene == 'clean' else partial(channel_job, scene, rx, fast=True)
    return packet_batches(pool, raw, np.arange(len(raw)), 8, render)


def lora_formal_reader(joint, reader, restored):
    iq = np.from_dlpack(restored.resolve_conj().contiguous().cpu())
    return np.asarray(joint.classify_aperture(reader, joint.received_aperture(iq, DEVICE)), dtype=np.int16)


def load_checkpoint(project, dataset):
    root = Path(project) / 'runs' / TRAIN[dataset]
    checkpoint = torch.load(root / 'model.pt', map_location=DEVICE, weights_only=True)
    proof = read(root / 'fit.json')
    validate_training_proof(proof, dataset)
    if checkpoint['proof'] != proof:
        raise ValueError('Frozen model and source-training proof differ')
    return checkpoint['model']


@torch.no_grad()
def predict_lora(rt, shard, shards, checkpoint_loader=load_checkpoint, channel_context=None):
    from experiments.pamf_lora_main import dura_real_gain_lora_probe_action as base
    from experiments.pamf_lora_main.data import TARGET
    joint, native, old, contract, reader, _, teacher, old_r17 = base.boot(rt)
    del teacher, old_r17
    from experiments.pamf_lora_main.dura_real_gain_scratch import LoRaScratchFusion
    from experiments.pamf_lora_main.w24_native_spectral_innovation import SpectralInnovation
    anchor = native.task_model(None, DEVICE)
    anchor.core.innovation = SpectralInnovation(phase_aware=True).to(DEVICE)
    model = LoRaScratchFusion(anchor).to(DEVICE).eval().requires_grad_(False)
    model.load_state_dict(checkpoint_loader(rt['project'], 'lora'), strict=True)
    root, source = Path(rt['run_root']), Path(old['source_root'])

    def decisions(raw):
        return lora_formal_reader(joint, reader, restore_lora(model, as_complex(raw)))

    if decisions(joint.source_role(source, contract, 'U_s')[0][:2]).shape != (2,):
        raise ValueError('Real checkpoint source U no-query smoke failed')
    target = Path(rt['native_target_root'])
    joint.target_contract(target)
    times = {}
    release = Path(rt['release_root']).resolve()
    prefer_release_imports(release)
    context = channel_context or multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=4, mp_context=context,
                             initializer=_select_channel_code, initargs=(release/'code',)) as pool:
        for rx in TARGET[shard::shards]:
            raw = joint.native(target, rx, 2000)
            for scene in VIEWS:
                started = monotonic()
                values = np.concatenate([decisions(batch) for batch in lora_formal_batches(pool, raw, scene, rx)])
                if values.shape != (2000,) or ((values < 0) | (values >= 10)).any():
                    raise ValueError('Invalid fixed-head LoRa predictions')
                np.save(root/'predictions'/f'{rx}__{scene}__fusion.npy', values, allow_pickle=False)
                times[f'{rx}/{scene}'] = monotonic()-started
                print('LORA_SCRATCH_FORMAL_VIEW', rx, scene, len(values), flush=True)
    write(root/f'shard-{shard}-frozen.json', dict(status='PREDICTIONS_FROZEN',
          receivers=list(TARGET[shard::shards]), views=list(VIEWS), per_receiver=2000,
          mode='fusion', target_truth_read=False, seconds=times))


def wisig_views(shard, shards):
    if not 0 <= shard < shards <= WISIG_WORKERS:
        raise ValueError('Invalid WiSig formal shard')
    return VIEWS[shard::shards]


def freeze_wisig_predictions(root, shards):
    times = {}
    for shard in range(shards):
        times_by_view = read(root/f'shard-{shard}-frozen.json')
        if tuple(times_by_view) != wisig_views(shard, shards):
            raise ValueError(f'Incomplete or misordered WiSig prediction shard {shard}')
        times.update(times_by_view)
    write(root/'predictions-frozen.json', dict(status='PREDICTIONS_FROZEN', count=WISIG_COUNT,
          views=list(VIEWS), modes=['fusion'], TX_truth_reads=0, target_fitting=False,
          runtime_batch=WISIG_BATCH, seconds={v:times[v] for v in VIEWS}, workers=shards))


def predict_wisig_view(path, received, decisions, view):
    count = len(received)
    output = np.lib.format.open_memmap(path, mode='w+', dtype=np.int16, shape=(count,))
    for begin in range(0, count, WISIG_BATCH):
        end = min(begin+WISIG_BATCH, count)
        value = decisions(received[begin:end])
        if value.shape != (end-begin,) or ((value < 0) | (value >= 6)).any():
            raise ValueError('Invalid fixed-head WiSig predictions')
        output[begin:end] = value
        if end % 8192 == 0:
            print('WISIG_SCRATCH_FORMAL_PROGRESS', view, end, flush=True)
    output.flush()


@torch.no_grad()
def predict_wisig(rt, checkpoint_loader=load_checkpoint, load_legacy_runtime=True, *, shard=0, shards=1):
    from experiments.cric_dura_comparison.bootstrap import numerical_policy
    from experiments.pamf_lora_main.dura_real_gain_fit import wisig_models
    from experiments.pamf_lora_main.dura_real_gain_wisig_dura_screen import load_dura
    views = wisig_views(shard, shards)
    numerical_policy()
    project, root = Path(rt['project']), Path(rt['run_root'])
    # Register the historical DURA runtime before importing the fresh model.
    if load_legacy_runtime:
        unused_pipeline = load_dura(project)
        del unused_pipeline
    else:
        source, ids, old_r17 = wisig_models(project, rt['frozen_sources'])
    from experiments.pamf_lora_main.dura_real_gain_scratch import WiSigScratchFusion
    if load_legacy_runtime:
        source, ids, old_r17 = wisig_models(project, rt['frozen_sources'])
    del old_r17
    original = importlib.import_module('experiments.pamf_unrolled_restore.wisig_anchored_window_source')
    config = read(project/'releases/20261125-phase1-wisig-native-fir-source-m4-r01-release/runtime.json')
    reader = original.tri.reader_factory(config).eval().requires_grad_(False)
    model = WiSigScratchFusion().to(DEVICE).eval().requires_grad_(False)
    model.load_state_dict(checkpoint_loader(project, 'wisig'), strict=True)

    def decisions(batch):
        wave = model(as_complex(batch))
        labels = original.classify(reader, wave).argmax(1).to(torch.int16).cpu()
        return np.from_dlpack(labels)

    if decisions(source[ids[:2]]).shape != (2,):
        raise ValueError('Real checkpoint source U no-query smoke failed')
    reference = project/'runs/20261019-phase1-restoration-formal-frozen-residual-s2026092701-r05/reference'
    manifest = read(reference/'manifest.json')
    if (manifest['status'], manifest['count'], manifest['views'], manifest['original_IQ_bytes_reused']) != (
            'FORMAL_REFERENCE_READY', WISIG_COUNT, list(VIEWS), True):
        raise ValueError('Original WiSig seven-view reference required')
    physical_ids = np.load(reference/'physical_ids.npy', allow_pickle=False)
    if physical_ids.shape != (WISIG_COUNT,) or len(np.unique(physical_ids)) != WISIG_COUNT:
        raise ValueError('Expected unique registered physical IDs')
    if shard == 0:
        np.save(root/'physical_ids.npy', physical_ids, allow_pickle=False)
    times = {}
    for view in views:
        received = np.load(reference/(view+'.npy'), mmap_mode='r', allow_pickle=False)
        if received.shape != (WISIG_COUNT, 2, 256):
            raise ValueError('Registered observation shape differs')
        started = monotonic()
        predict_wisig_view(root/f'{view}.prediction.npy', received, decisions, view)
        torch.cuda.synchronize()
        times[view] = monotonic()-started
        print('WISIG_SCRATCH_FORMAL_VIEW', view, WISIG_COUNT, flush=True)
    write(root/f'shard-{shard}-frozen.json', times)
    if shards == 1:
        freeze_wisig_predictions(root, shards)


def wait_for_source(rt, root):
    source_state = Path(rt['project'])/'runs'/TRAIN[rt['dataset']]/'state.json'
    while True:
        state = read(source_state)
        if state['status'] == 'SOURCE_FROZEN':
            return
        if state['status'] != 'FIT':
            raise RuntimeError(f"Source training did not freeze: {state['status']}")
        try:
            os.kill(state['pid'], 0)
        except ProcessLookupError as error:
            raise RuntimeError('Source worker disappeared before freeze') from error
        write(root/'state.json', dict(status='WAIT_SOURCE', source_run=TRAIN[rt['dataset']],
                                     source_pid=state['pid']), exclusive=False)
        time.sleep(30)


def dispatch(runtime):
    rt = read(runtime)
    dataset = rt['dataset']
    if dataset not in RUNS or rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected formal run')
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    try:
        wait_for_source(rt, root)
        available = set(free_gpus())
        # Disjoint sets avoid this task placing two workers on one GPU.
        candidates = (1, 2, 4) if dataset == 'lora' else (6, 0, 3)
        gpus = [gpu for gpu in candidates if gpu in available]
        if not gpus:
            raise RuntimeError('No registered GPU has enough free memory')
        if dataset == 'lora':
            (root/'predictions').mkdir()
        workers = []
        for shard, gpu in enumerate(gpus):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
            command = [sys.executable, '-u', '-m', __spec__.name, 'predict', str(runtime), str(shard), str(len(gpus))]
            with (root/f'predict-{shard}.log').open('x', encoding='utf-8') as log:
                proc = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            workers.append(proc)
        write(root/'state.json', dict(status='PREDICT', pids=[p.pid for p in workers], gpus=gpus), exclusive=False)
        codes = [p.wait() for p in workers]
        if any(codes):
            raise RuntimeError(f'Formal worker failure {codes}; retain partial artifacts')
        if dataset == 'lora':
            from experiments.pamf_lora_main.data import TARGET
            receipts = [read(root/f'shard-{i}-frozen.json') for i in range(len(gpus))]
            if sorted(rx for receipt in receipts for rx in receipt['receivers']) != sorted(TARGET):
                raise ValueError('Missing or duplicate registered receiver')
            write(root/'predictions-frozen.json', dict(status='PREDICTIONS_FROZEN', receivers=list(TARGET),
                  views=list(VIEWS), per_receiver=2000, mode='fusion', target_truth_read=False, shards=receipts))
        elif len(gpus) > 1:
            freeze_wisig_predictions(root, len(gpus))
        write(root/'state.json', dict(status='PREDICTIONS_FROZEN', gpus=gpus), exclusive=False)
    except Exception as error:
        write(root/'state.json', dict(status='FAILED', error=str(error)), exclusive=False)
        raise


def publish(repo, output, context, ssh_config, dataset):
    from experiments.pamf_lora_main.publish import release, release_commit
    from experiments.pamf_lora_main.dura_real_gain_fit import LORA_ACTION, LORA_GAIN, WISIG_PARENT
    from experiments.pamf_lora_main.dura_real_gain_wisig_dura_screen import R69_RUN, R69_RELEASE
    source = read(context)
    rt = {key: source[key] for key in ('project', 'python', 'frozen_sources')}
    project, run = PurePosixPath(rt['project']), RUNS[dataset]
    runs, releases = project/'runs', project/'releases'
    target = releases/'20261122-phase1-lora-full-aligned-data-r01-release/data/target'
    external = ([runs/TRAIN[dataset], runs/LORA_ACTION, runs/LORA_GAIN, releases/f'{LORA_GAIN}-release', target]
                if dataset == 'lora' else
                [runs/TRAIN[dataset], runs/R69_RUN, runs/WISIG_PARENT, releases/R69_RELEASE,
                 runs/'20261019-phase1-restoration-formal-frozen-residual-s2026092701-r05/reference',
                 releases/'20261125-phase1-wisig-native-fir-source-m4-r01-release'])
    rt.update(dataset=dataset, run_id=run, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases/f'{run}-release'), run_root=str(runs/run),
              native_target_root=str(target), external_releases=[str(path) for path in external])
    release(repo, output, rt, ssh_config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    commands.add_parser('dispatch').add_argument('runtime', type=Path)
    predict = commands.add_parser('predict')
    predict.add_argument('runtime', type=Path)
    predict.add_argument('shard', type=int)
    predict.add_argument('shards', type=int)
    pub = commands.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+field, type=Path, required=True)
    pub.add_argument('--dataset', choices=tuple(RUNS), required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    if action == 'publish':
        publish(**args)
    elif action == 'dispatch':
        dispatch(args['runtime'])
    else:
        rt = read(args['runtime'])
        if rt['dataset'] == 'lora':
            predict_lora(rt, args['shard'], args['shards'])
        else:
            predict_wisig(rt, shard=args['shard'], shards=args['shards'])
