"""Full truth-blind prediction for the two screen-qualified R17 prior fits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import multiprocessing
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_stationary_prior_run as screened
from experiments.pamf_lora_main.data import TARGET
from experiments.pamf_lora_main.dura_real_gain_formal_score import (
    VIEWS, load_vector, score_lora, score_wisig, validate_frozen,
)
from experiments.pamf_lora_main.dura_real_gain_stage_trust import TrustedStageRecovery
from experiments.pamf_restoration.models import complex_iq, pair


RUNS = {'lora': '20261202-phase1-lora-r17-prior-formal-s2026120581-r01',
        'wisig': '20261202-phase1-wisig-r17-prior-formal-s2026120589-r01'}
GPUS = {'lora': (5, 3), 'wisig': (7, 1)}
BATCHES = {'lora': (32, 16, 8), 'wisig': (512, 256, 128)}
CLASSES = {'lora': 10, 'wisig': 6}
LORA_COUNT = 2000
WISIG_COUNT = 168000
base = screened.base


def lora_receivers(shard, workers):
    return TARGET[shard::workers]


def wisig_span(shard, workers):
    return shard * WISIG_COUNT // workers, (shard + 1) * WISIG_COUNT // workers


def fit_state(rt):
    dataset = rt['dataset']
    root = Path(rt['project']) / 'runs' / screened.RUNS[dataset]
    proof = read(root / 'fit.json')
    if any(proof.get(k) != v for k, v in screened.expected(dataset).items()):
        raise ValueError('Expected the exact selected legal R17 source fit')
    if read(root / 'state.json')['status'] != 'PREDICTIONS_FROZEN':
        raise ValueError('The registered source fit and screen must already be frozen')
    checkpoint = torch.load(root / 'model.pt', map_location=base.DEVICE, weights_only=True)
    if checkpoint['proof'] != proof:
        raise ValueError('Frozen weight and source proof differ')
    return proof, checkpoint['model']


def source_smoke(decisions, sample, dataset):
    expected = decisions(sample)
    if expected.shape != (2,):
        raise ValueError('Actual source IQ no-query smoke failed')
    for batch in BATCHES[dataset]:
        try:
            outputs = decisions(np.concatenate([sample] * (batch // 2), axis=0))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            continue
        if outputs.shape != (batch,) or not np.array_equal(outputs, np.tile(expected, batch // 2)):
            raise ValueError('The registered batch must preserve real source decisions')
        return batch
    raise RuntimeError('No registered packet batch fits this N607 worker')


def predict_lora(rt, decide, batch, shard, workers):
    from experiments.pamf_lora_main.dura_real_gain_crossfit_screen import _select_channel_code
    from experiments.pamf_lora_main.dura_real_gain_packet_batches import packet_batches
    from experiments.pamf_lora_main.w24_native_full_channel import channel_job
    from experiments.pamf_lora_main import w24_joint_pamf

    target, root = Path(rt['native_target_root']), Path(rt['run_root'])
    w24_joint_pamf.target_contract(target)
    release = Path(rt['release_root']).resolve()
    sys.path.insert(0, str(release))
    receivers = lora_receivers(shard, workers)
    timings = {}
    with ProcessPoolExecutor(max_workers=6, mp_context=multiprocessing.get_context('spawn'),
                             initializer=_select_channel_code, initargs=(release / 'code',)) as pool:
        for receiver in receivers:
            raw = w24_joint_pamf.native(target, receiver, LORA_COUNT)
            for view in VIEWS:
                start = monotonic()
                render = None if view == 'clean' else partial(channel_job, view, receiver, fast=True)
                batches = packet_batches(pool, raw, np.arange(LORA_COUNT), batch, render)
                decisions = np.concatenate([decide(wave) for wave in batches])
                if decisions.shape != (LORA_COUNT,):
                    raise ValueError('Incomplete formal LoRa receiver/view')
                path = root / 'predictions' / f'{receiver}__{view}__fusion.npy'
                with path.open('xb') as stream:
                    np.save(stream, decisions, allow_pickle=False)
                timings[f'{receiver}/{view}'] = monotonic() - start
                print('R17_FORMAL_VIEW', receiver, view, len(decisions), flush=True)
    return dict(receivers=list(receivers), seconds=timings)


def wisig_reference(rt):
    from experiments.pamf_lora_main.dura_real_gain_crossfit_screen import REFERENCE

    return Path(rt['project']) / 'runs' / REFERENCE


def predict_wisig(rt, decide, batch, shard, workers):
    reference, root = wisig_reference(rt), Path(rt['run_root'])
    manifest = read(reference / 'manifest.json')
    if (manifest['status'], manifest['count'], manifest['views'], manifest['original_IQ_bytes_reused']) != (
            'FORMAL_REFERENCE_READY', WISIG_COUNT, list(VIEWS), True):
        raise ValueError('Expected the registered seven-view WiSig IQ reference')
    start, end = wisig_span(shard, workers)
    timings = {}
    for view in VIEWS:
        started = monotonic()
        received = np.load(reference / f'{view}.npy', mmap_mode='r', allow_pickle=False)
        if received.shape != (WISIG_COUNT, 2, 256) or received.dtype != np.float32:
            raise ValueError('Unexpected registered WiSig reference shape or dtype')
        out = np.empty(end - start, dtype=np.int16)
        for left in range(start, end, batch):
            right = min(left + batch, end)
            out[left - start:right - start] = decide(received[left:right])
            if (right - start) % (batch * 32) == 0:
                print('R17_FORMAL_PROGRESS', view, right - start, end - start, flush=True)
        with (root / f'{shard}__{view}.npy').open('xb') as stream:
            np.save(stream, out, allow_pickle=False)
        timings[view] = monotonic() - started
        print('R17_FORMAL_VIEW', shard, view, len(out), flush=True)
    return dict(start=start, end=end, seconds=timings)


def stationary_recovery(rt, inherited, fit_loader):
    proof, weights = fit_loader(rt)
    model = TrustedStageRecovery(inherited, proof['source_anchor']).to(base.DEVICE).eval()
    model.load_state_dict(weights, strict=True)
    return partial(model.requires_grad_(False), routing=screened.stage.ROUTING)


@torch.no_grad()
def predict(rt, shard, *, gpu=None, fit_loader=fit_state, bind_recovery=None, benchmark=False):
    dataset = rt['dataset']
    gpus = GPUS[dataset]
    if not 0 <= shard < len(gpus):
        raise ValueError('Unexpected formal prediction shard')
    assigned_gpu = gpus[shard] if gpu is None else gpu
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(assigned_gpu):
        raise ValueError('Expected the fixed N607 worker assignment')
    numerical_policy()
    original, source, ids, inherited, teacher = base.bind_source(rt)
    recover = (stationary_recovery(rt, inherited, fit_loader) if bind_recovery is None
               else bind_recovery(rt, inherited))

    def decisions(raw):
        received = original.joint.as_complex(np.array(raw, copy=True))
        native = pair(received) if dataset == 'wisig' else received
        restored = recover(native)
        if restored.shape != native.shape or restored.dtype != native.dtype or not bool(restored.isfinite().all()):
            raise ValueError('Invalid frozen native fusion output')
        waveform = complex_iq(restored) if dataset == 'wisig' else restored
        logits = teacher(waveform)
        if logits.shape != (len(raw), CLASSES[dataset]) or not bool(logits.isfinite().all()):
            raise ValueError('Invalid original default-head logits')
        return np.from_dlpack(logits.argmax(-1).to(torch.int16).cpu()).copy()

    sample = original.joint.source_io.packet_arrays(source, ids[:2], dataset)
    batch = source_smoke(decisions, sample, dataset)
    print('R17_FORMAL_REAL_SOURCE_NO_QUERY_SMOKE_PASS', dataset, shard, batch, flush=True)
    if benchmark and shard == 0:
        for _ in range(8):
            decisions(sample[:1])
        milliseconds = []
        for _ in range(20):
            torch.cuda.synchronize()
            started = monotonic()
            decisions(sample[:1])
            torch.cuda.synchronize()
            milliseconds.append(1000 * (monotonic() - started))
        write(Path(rt['run_root']) / 'source-b1.json',
              dict(batch=1, warmups=8, trials=20, gpu=assigned_gpu, model=torch.cuda.get_device_name(),
                   median_ms=float(np.median(milliseconds)), p95_ms=float(np.quantile(milliseconds, .95)),
                   scope='registered legal source IQ through recovery and default-head decision'))
    details = (predict_lora(rt, decisions, batch, shard, len(gpus)) if dataset == 'lora'
               else predict_wisig(rt, decisions, batch, shard, len(gpus)))
    write(Path(rt['run_root']) / f'shard-{shard}-frozen.json',
          dict(status='PREDICTIONS_FROZEN', shard=shard, views=list(VIEWS), target_truth_read=False,
               batch=batch, peak_cuda_bytes=torch.cuda.max_memory_allocated(), **details))


def freeze(rt, *, source_run=None):
    dataset, root = rt['dataset'], Path(rt['run_root'])
    workers = len(GPUS[dataset])
    shards = [read(root / f'shard-{i}-frozen.json') for i in range(workers)]
    for i, part in enumerate(shards):
        if (part['status'], part['shard'], part['views'], part['target_truth_read']) != (
                'PREDICTIONS_FROZEN', i, list(VIEWS), False):
            raise ValueError('A formal shard is incomplete or did not stay truth-blind')
    common = dict(status='PREDICTIONS_FROZEN', views=list(VIEWS), target_truth_read=False,
                  target_fitting=False, source_run=source_run or screened.RUNS[dataset], shards=shards)
    if dataset == 'lora':
        for i, part in enumerate(shards):
            if part['receivers'] != list(lora_receivers(i, workers)):
                raise ValueError('Formal LoRa receiver coverage differs')
        for receiver in TARGET:
            for view in VIEWS:
                load_vector(root / 'predictions' / f'{receiver}__{view}__fusion.npy', LORA_COUNT, CLASSES[dataset])
        common.update(receivers=list(TARGET), per_receiver=LORA_COUNT, mode='fusion', count=LORA_COUNT * len(TARGET))
    else:
        ids = np.load(wisig_reference(rt) / 'physical_ids.npy', allow_pickle=False)
        if ids.shape != (WISIG_COUNT,) or len(np.unique(ids)) != WISIG_COUNT:
            raise ValueError('Unexpected registered WiSig physical population')
        for i, part in enumerate(shards):
            if (part['start'], part['end']) != wisig_span(i, workers):
                raise ValueError('WiSig packet shard coverage differs')
        for view in VIEWS:
            pieces = [load_vector(root / f'{i}__{view}.npy', p['end'] - p['start'], CLASSES[dataset])
                      for i, p in enumerate(shards)]
            with (root / f'{view}.prediction.npy').open('xb') as stream:
                np.save(stream, np.concatenate(pieces), allow_pickle=False)
        with (root / 'physical_ids.npy').open('xb') as stream:
            np.save(stream, ids, allow_pickle=False)
        common.update(count=WISIG_COUNT, modes=['fusion'], TX_truth_reads=0)
    write(root / 'predictions-frozen.json', common)


def dispatch(rt, runtime):
    dataset, root = rt['dataset'], Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    gpus = GPUS[dataset]
    try:
        memory = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True)
        free = {int(i): int(mib) for i, mib in (row.split(',') for row in memory.splitlines())}
        if any(free[gpu] < 8192 for gpu in gpus):
            raise RuntimeError('One registered N607 worker lacks its free VRAM')
        if dataset == 'lora':
            (root / 'predictions').mkdir()
        workers = []
        for index, gpu in enumerate(gpus):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
            cmd = [sys.executable, '-u', '-m', __spec__.name, 'predict', str(runtime), str(index)]
            with (root / f'predict-{index}.log').open('x', encoding='utf8') as log:
                workers.append(subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                                stderr=subprocess.STDOUT))
        write(root / 'state.json', dict(status='PREDICT', pids=[p.pid for p in workers], gpus=list(gpus)), exclusive=False)
        codes = [p.wait() for p in workers]
        if any(codes):
            raise RuntimeError(f'Formal prediction worker failure {codes}. Preserve partial artifacts.')
        freeze(rt)
        write(root / 'state.json', dict(status='PREDICTIONS_FROZEN', gpus=list(gpus)), exclusive=False)
    except Exception as error:
        write(root / 'state.json', dict(status='FAILED', error=str(error)), exclusive=False)
        raise


def qualified_scoring(lora, wisig, *, source_runs=screened.RUNS):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Independent CPU-only truth-side scoring required')
    for dataset, root, count in (('lora', lora, LORA_COUNT * len(TARGET)), ('wisig', wisig, WISIG_COUNT)):
        meta = validate_frozen(root, count, 'fusion')
        if meta['source_run'] != source_runs[dataset]:
            raise ValueError('Expected both qualified full R17 matrices before truth')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('dispatch').add_argument('runtime', type=Path)
    predict_cmd = actions.add_parser('predict')
    predict_cmd.add_argument('runtime', type=Path)
    predict_cmd.add_argument('shard', type=int)
    publish = actions.add_parser('publish')
    for arg in ('repo', 'output', 'context', 'ssh-config'):
        publish.add_argument('--' + arg, type=Path, required=True)
    publish.add_argument('--dataset', choices=tuple(RUNS), required=True)
    lora_score = actions.add_parser('score-lora')
    for arg in ('prediction', 'other-prediction', 'control', 'historical', 'data', 'panel', 'output'):
        lora_score.add_argument('--' + arg, type=Path, required=True)
    wisig_score = actions.add_parser('score-wisig')
    for arg in ('project', 'output'):
        wisig_score.add_argument('--' + arg, type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'score-lora':
        qualified_scoring(args.prediction, args.other_prediction)
        score_lora(args.prediction, args.control, args.historical, args.data, args.output, exclude_panel=args.panel)
        return
    if args.action == 'score-wisig':
        runs = args.project / 'runs'
        qualified_scoring(runs / RUNS['lora'], runs / RUNS['wisig'])
        exclude = (*screened.history('wisig'), screened.RUNS['wisig'])
        score_wisig(args.project, args.output, candidate_run=RUNS['wisig'],
                    exclude_panels=exclude, expected_excluded=7400)
        return
    if args.action == 'publish':
        d = args.dataset
        selected = PurePosixPath(screened.RUNS[d])
        base.publish(args.repo, args.output, args.context, args.ssh_config, d, runner=__spec__.name,
                     runs_by_dataset=RUNS, panel_history=(str(selected),),
                     additional_sources=tuple(str(selected / f) for f in ('model.pt', 'fit.json', 'screen-frozen.json')))
        return
    rt = read(args.runtime)
    if rt['run_id'] != RUNS[rt['dataset']]:
        raise ValueError('Unexpected formal R17 prior run identity')
    if args.action == 'dispatch':
        dispatch(rt, args.runtime)
    else:
        predict(rt, args.shard)


if __name__ == '__main__':
    main()
