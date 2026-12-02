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


def source_smoke(decisions, sample, dataset, *, arms=None):
    expected = decisions(sample)
    expected_shape = (2,) if arms is None else (2, arms)
    if expected.shape != expected_shape:
        raise ValueError('Actual source IQ no-query smoke failed')
    for batch in BATCHES[dataset]:
        try:
            outputs = decisions(np.concatenate([sample] * (batch // 2), axis=0))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            continue
        repeated = np.concatenate([expected] * (batch // 2), axis=0)
        if not np.array_equal(outputs, repeated):
            raise ValueError('The registered batch must preserve real source decisions')
        return batch
    raise RuntimeError('No registered packet batch fits this N607 worker')


def predict_lora(rt, decide, batch, shard, workers, *, mode_roots=()):
    from experiments.pamf_lora_main.dura_real_gain_crossfit_screen import _select_channel_code
    from experiments.pamf_lora_main.dura_real_gain_packet_batches import packet_batches
    from experiments.pamf_lora_main.w24_native_full_channel import channel_job
    from experiments.pamf_lora_main import w24_joint_pamf

    target, root = Path(rt['native_target_root']), Path(rt['run_root'])
    w24_joint_pamf.target_contract(target)
    release = Path(rt['release_root']).resolve()
    sys.path.insert(0, str(release))
    receivers = lora_receivers(shard, workers)
    roots = mode_roots or (root,)
    output_shape = (LORA_COUNT, len(roots)) if mode_roots else (LORA_COUNT,)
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
                if decisions.shape != output_shape:
                    raise ValueError('Incomplete formal LoRa receiver/view')
                for variant, decision in zip(roots, decisions.reshape(LORA_COUNT, len(roots)).T, strict=True):
                    path = variant / 'predictions' / f'{receiver}__{view}__fusion.npy'
                    with path.open('xb') as stream:
                        np.save(stream, decision, allow_pickle=False)
                timings[f'{receiver}/{view}'] = monotonic() - start
                print('R17_FORMAL_VIEW', receiver, view, len(decisions), flush=True)
    return dict(receivers=list(receivers), seconds=timings)


def wisig_reference(rt):
    from experiments.pamf_lora_main.dura_real_gain_crossfit_screen import REFERENCE

    return Path(rt['project']) / 'runs' / REFERENCE


def predict_wisig(rt, decide, batch, shard, workers, *, mode_roots=()):
    reference, root = wisig_reference(rt), Path(rt['run_root'])
    manifest = read(reference / 'manifest.json')
    if (manifest['status'], manifest['count'], manifest['views'], manifest['original_IQ_bytes_reused']) != (
            'FORMAL_REFERENCE_READY', WISIG_COUNT, list(VIEWS), True):
        raise ValueError('Expected the registered seven-view WiSig IQ reference')
    start, end = wisig_span(shard, workers)
    roots = mode_roots or (root,)
    output_shape = (end - start, len(roots)) if mode_roots else (end - start,)
    timings = {}
    for view in VIEWS:
        started = monotonic()
        received = np.load(reference / f'{view}.npy', mmap_mode='r', allow_pickle=False)
        if received.shape != (WISIG_COUNT, 2, 256) or received.dtype != np.float32:
            raise ValueError('Unexpected registered WiSig reference shape or dtype')
        out = np.empty(output_shape, dtype=np.int16)
        for left in range(start, end, batch):
            right = min(left + batch, end)
            decisions = decide(received[left:right])
            if decisions.shape != (right - left, *output_shape[1:]):
                raise ValueError('Unexpected formal WiSig decision batch')
            out[left - start:right - start] = decisions
            if (right - start) % (batch * 32) == 0:
                print('R17_FORMAL_PROGRESS', view, right - start, end - start, flush=True)
        for variant, decision in zip(roots, out.reshape(end - start, len(roots)).T, strict=True):
            with (variant / f'{shard}__{view}.npy').open('xb') as stream:
                np.save(stream, decision, allow_pickle=False)
        timings[view] = monotonic() - started
        print('R17_FORMAL_VIEW', shard, view, len(out), flush=True)
    return dict(start=start, end=end, seconds=timings)


@torch.no_grad()
def predict(rt, shard):
    dataset = rt['dataset']
    gpus = GPUS[dataset]
    if not 0 <= shard < len(gpus) or os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpus[shard]):
        raise ValueError('Expected the fixed N607 worker assignment')
    numerical_policy()
    original, source, ids, inherited, teacher = base.bind_source(rt)
    proof, weights = fit_state(rt)
    model = TrustedStageRecovery(inherited, proof['source_anchor']).to(base.DEVICE).eval()
    model.load_state_dict(weights, strict=True)
    model.requires_grad_(False)
    del weights

    def decisions(raw):
        received = original.joint.as_complex(np.array(raw, copy=True))
        native = pair(received) if dataset == 'wisig' else received
        restored = model(native, routing=screened.stage.ROUTING)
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
    details = (predict_lora(rt, decisions, batch, shard, len(gpus)) if dataset == 'lora'
               else predict_wisig(rt, decisions, batch, shard, len(gpus)))
    write(Path(rt['run_root']) / f'shard-{shard}-frozen.json',
          dict(status='PREDICTIONS_FROZEN', shard=shard, views=list(VIEWS), target_truth_read=False,
               batch=batch, peak_cuda_bytes=torch.cuda.max_memory_allocated(), **details))


def freeze(rt, *, workers=None, source_run=None):
    dataset, root = rt['dataset'], Path(rt['run_root'])
    workers = len(GPUS[dataset]) if workers is None else workers
    shards = [read(root / f'shard-{i}-frozen.json') for i in range(workers)]
    for i, part in enumerate(shards):
        if (part['status'], part['shard'], part['views'], part['target_truth_read']) != (
                'PREDICTIONS_FROZEN', i, list(VIEWS), False):
            raise ValueError('A formal shard is incomplete or did not stay truth-blind')
    source = screened.RUNS[dataset] if source_run is None else source_run
    common = dict(status='PREDICTIONS_FROZEN', views=list(VIEWS), target_truth_read=False,
                  target_fitting=False, source_run=source, shards=shards)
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


def qualified_scoring(lora, wisig):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Independent CPU-only truth-side scoring required')
    for dataset, root, count in (('lora', lora, LORA_COUNT * len(TARGET)), ('wisig', wisig, WISIG_COUNT)):
        meta = validate_frozen(root, count, 'fusion')
        if meta['source_run'] != screened.RUNS[dataset]:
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
