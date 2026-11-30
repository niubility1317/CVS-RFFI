"""Freeze the retrained explored LoRa joint fusion on the full matrix."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time
from time import monotonic

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_lora_probe_action as base
from experiments.pamf_lora_main.data import TARGET
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, LORA_ACTION
from experiments.pamf_lora_main.dura_real_gain_fit import as_complex
from experiments.pamf_lora_main.dura_real_gain_packet_batches import packet_batches
from experiments.pamf_lora_main.dura_real_gain_packet2d import PacketR17Gain
from experiments.pamf_lora_main.dura_real_gain_unroll import fused_anchor_unroll
from experiments.pamf_lora_main.dura_real_gain_formal_resources import occupied
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale

RUN = '20261129-phase1-lora-best-formal-s2026114705-r01'
TRAIN = '20261129-phase1-lora-best-retrain-s2026114689-r01'
COUNT, BATCH = 2000, 8


def wait_for_source(project, root):
    source_state = Path(project) / 'runs' / TRAIN / 'state.json'
    while True:
        state = read(source_state)
        if state['status'] == 'SOURCE_FROZEN':
            return
        if state['status'] != 'FIT':
            raise RuntimeError(f"Source training did not freeze: {state['status']}")
        write(root / 'state.json', dict(status='WAIT_SOURCE', source_run=TRAIN,
              source_pid=state['pid']), exclusive=False)
        time.sleep(30)


@torch.no_grad()
def predict(rt, shard, shards):
    joint, native, old, contract, reader, _, baseline, _ = base.boot(rt)
    from experiments.pamf_lora_main.w24_native_full import VIEWS, channel_job
    project, root, source = Path(rt['project']), Path(rt['run_root']), Path(old['source_root'])
    trained = project / 'runs' / TRAIN
    checkpoint = torch.load(trained / 'gain.pt', map_location=DEVICE, weights_only=True)
    proof = read(trained / 'fit.json')
    if (checkpoint['proof'] != proof or (proof['status'], proof['seed'], proof['updates']) !=
            ('SOURCE_FROZEN', 2026114689, 1500) or not proof['F_frozen'] or
            any(proof[k] for k in ('U_truth_reads', 'V_reads', 'target_reads'))):
        raise ValueError('Expected lawful fixed source-only LoRa phase-gain checkpoint')
    gain = PacketR17Gain(1024).to(DEVICE).eval().requires_grad_(False)
    gain.load_state_dict(checkpoint['weights'], strict=True)
    candidate = native.dura_model(project / 'runs' / LORA_ACTION, contract, DEVICE).eval().requires_grad_(False)
    candidate.coarse.load_state_dict(checkpoint['coarse'], strict=True)
    candidate.estimator.load_state_dict(checkpoint['estimator'], strict=True)
    candidate.priors.load_state_dict(checkpoint['priors'], strict=True)

    def decisions(raw):
        y = as_complex(raw)
        scale = packet_scale(y)
        normalized = y / scale
        anchor = baseline(normalized)[0]
        restored = fused_anchor_unroll(candidate, gain, normalized, anchor) * scale
        iq = np.asarray(restored.contiguous().view(torch.float32).tolist(), dtype=np.float32).view(np.complex64)
        result = joint.classify_aperture(reader, joint.received_aperture(iq, DEVICE))
        return np.asarray(result, dtype=np.int16)

    if decisions(joint.source_role(source, contract, 'U_s')[0][:2]).shape != (2,):
        raise ValueError('Real-checkpoint source U no-query smoke failed')
    target = Path(rt['native_target_root'])
    joint.target_contract(target)
    output = root / 'predictions'
    times = {}
    indices = np.arange(COUNT)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for rx in TARGET[shard::shards]:
            raw = joint.native(target, rx, COUNT)
            for scene in VIEWS:
                started = monotonic()
                make_view = None if scene == 'clean' else partial(channel_job, scene, rx)
                values = np.concatenate([decisions(waves) for waves in packet_batches(pool,raw,indices,BATCH,make_view)])
                if values.shape != (COUNT,) or ((values < 0) | (values >= 10)).any():
                    raise ValueError('Invalid frozen default-head predictions')
                np.save(output / f'{rx}__{scene}__fusion.npy', values, allow_pickle=False)
                times[f'{rx}/{scene}'] = monotonic() - started
                print('LORA_BEST_FORMAL_VIEW', rx, scene, COUNT, flush=True)
    write(root / f'shard-{shard}-frozen.json', dict(status='PREDICTIONS_FROZEN',
          receivers=list(TARGET[shard::shards]), views=list(VIEWS), per_receiver=COUNT,
          mode='fusion', target_truth_read=False, seconds=times))


def dispatch(runtime):
    rt = read(runtime)
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    try:
        wait_for_source(rt['project'], root)
        available = set(free_gpus()) - occupied(rt['project'], RUN)
        gpus = [g for g in (1, 0, 4, 7, 6, 2, 5, 3) if g in available][:3]
        if not gpus:
            raise RuntimeError('No registered GPU has 8 GiB free')
        (root / 'predictions').mkdir()
        workers = []
        for shard, gpu in enumerate(gpus):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
            with (root / f'predict-{shard}.log').open('x', encoding='utf-8') as log:
                proc = subprocess.Popen([sys.executable, '-u', '-m', __spec__.name, 'predict', str(runtime),
                                         str(shard), str(len(gpus))], env=env, stdin=subprocess.DEVNULL,
                                        stdout=log, stderr=subprocess.STDOUT)
            workers.append(proc)
        write(root / 'state.json', dict(status='PREDICT', pids=[p.pid for p in workers], gpus=gpus), exclusive=False)
        codes = [proc.wait() for proc in workers]
        if any(codes):
            raise RuntimeError(f'Formal LoRa shard failure {codes}; preserve partial artifacts')
        from experiments.pamf_lora_main.w24_native_full import VIEWS
        receipts = [read(root / f'shard-{i}-frozen.json') for i in range(len(gpus))]
        if sorted(rx for receipt in receipts for rx in receipt['receivers']) != sorted(TARGET):
            raise ValueError('All registered receivers must complete exactly once')
        write(root / 'predictions-frozen.json', dict(status='PREDICTIONS_FROZEN', receivers=list(TARGET),
              views=list(VIEWS), per_receiver=COUNT, mode='fusion', target_truth_read=False,
              shards=receipts, note='Independent truth-side scoring follows full candidate and control freeze.'))
        write(root / 'state.json', dict(status='PREDICTIONS_FROZEN', gpus=gpus), exclusive=False)
    except Exception as error:
        write(root / 'state.json', dict(status='FAILED', error=str(error)), exclusive=False)
        raise


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit
    source = read(context)
    rt = {key: source[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    target = releases / '20261122-phase1-lora-full-aligned-data-r01-release/data/target'
    rt.update(run_id=RUN, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases / f'{RUN}-release'), run_root=str(runs / RUN), native_target_root=str(target),
              external_releases=[str(runs / value) for value in (TRAIN, LORA_ACTION, base.LORA_GAIN)] +
              [str(target), str(releases / f'{base.LORA_GAIN}-release')])
    release(repo, output, rt, ssh_config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    commands.add_parser('dispatch').add_argument('runtime', type=Path)
    predict_parser = commands.add_parser('predict')
    predict_parser.add_argument('runtime', type=Path)
    predict_parser.add_argument('shard', type=int)
    predict_parser.add_argument('shards', type=int)
    pub = commands.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--' + field, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    if action == 'publish':
        publish(**args)
    elif action == 'dispatch':
        dispatch(args['runtime'])
    else:
        predict(read(args['runtime']), args['shard'], args['shards'])
