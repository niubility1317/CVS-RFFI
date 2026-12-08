"""Frozen standalone recovery on the registered physical target packets."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.data import TARGET
from experiments.pamf_lora_main.dura_real_gain_fit import activate_wisig_archive
from experiments.pamf_lora_main.independent_relative_map import IndependentRelativeMap
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher


FORMAL_ARCHIVE = '20261202-phase1-unified-r17-relative-map-4800-formal-s2026122941-r02'
WISIG_REFERENCE = '20261019-phase1-restoration-formal-frozen-residual-s2026092701-r05/reference'
LORA_REFERENCE = '20261122-phase1-lora-full-aligned-data-r01-release/data/target'
VIEWS = ('clean', 'practical_high', 'practical_mid', 'practical_low_suburban',
         'practical_high_urban', 'practical_mid_urban', 'practical_low_urban')
COUNTS = {'lora': 30000, 'wisig': 168000}
CLASSES = {'lora': 10, 'wisig': 6}
BATCH = {'lora': 16, 'wisig': 256}


def archive_paths(project):
    archive = project / 'releases' / (FORMAL_ARCHIVE + '-release')
    activate_wisig_archive(archive)
    return archive


def lora_renderer_init(project):
    archive = archive_paths(project)
    sys.path.insert(0, str(archive / 'code'))
    from leo_practical import channel

    if Path(channel.__file__).resolve().parent != archive / 'code' / 'leo_practical':
        raise ValueError('Expected the same archived Full channel as the fixed target control')


def save_decisions(path, decisions, side, count):
    if (decisions.shape != (count,) or decisions.dtype != np.int16
            or ((decisions < 0) | (decisions >= CLASSES[side])).any()):
        raise ValueError('Invalid native target prediction vector')
    with path.open('xb') as out:
        np.save(out, decisions, allow_pickle=False)


def predict_lora(project, root, decide):
    from experiments.pamf_lora_main.dura_real_gain_packet_batches import packet_batches
    from experiments.pamf_lora_main.full_packet_views import native, target_contract
    from experiments.pamf_lora_main.w24_native_full_channel import channel_job

    target = project / 'releases' / LORA_REFERENCE
    target_contract(target)
    out = root / 'predictions'
    out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=6, mp_context=multiprocessing.get_context('spawn'),
                             initializer=lora_renderer_init, initargs=(project,)) as pool:
        for receiver in TARGET:
            iq = native(target, receiver, 2000)
            for view in VIEWS:
                render = None if view == 'clean' else partial(channel_job, view, receiver, fast=True)
                values = np.concatenate([decide(wave) for wave in
                                         packet_batches(pool, iq, np.arange(2000), BATCH['lora'], render)])
                save_decisions(out / f'{receiver}__{view}__fusion.npy', values, 'lora', 2000)
                print('INDEPENDENT_FORMAL_VIEW', receiver, view, 2000, flush=True)
    return dict(receivers=list(TARGET), per_receiver=2000, mode='fusion')


def predict_wisig(project, root, decide):
    reference = project / 'runs' / WISIG_REFERENCE
    count = COUNTS['wisig']
    manifest = read(reference / 'manifest.json')
    if (manifest['status'], manifest['count'], manifest['views'], manifest['original_IQ_bytes_reused']) != (
            'FORMAL_REFERENCE_READY', count, list(VIEWS), True):
        raise ValueError('Expected the matched full WiSig target observation reference')
    ids = np.load(reference / 'physical_ids.npy', allow_pickle=False)
    if ids.shape != (count,) or len(np.unique(ids)) != count:
        raise ValueError('Expected the unique registered WiSig physical population')
    with (root / 'physical_ids.npy').open('xb') as out:
        np.save(out, ids, allow_pickle=False)
    for view in VIEWS:
        iq = np.load(reference / (view + '.npy'), mmap_mode='r', allow_pickle=False)
        if iq.shape != (count, 2, 256) or iq.dtype != np.float32:
            raise ValueError('Unexpected native WiSig target observation')
        values = np.concatenate([decide(iq[left:left+BATCH['wisig']])
                                 for left in range(0, count, BATCH['wisig'])])
        save_decisions(root / f'{view}.prediction.npy', values, 'wisig', count)
        print('INDEPENDENT_FORMAL_VIEW', 'wisig', view, count, flush=True)
    return dict(modes=['fusion'], TX_truth_reads=0)


@torch.no_grad()
def predict(runtime, side):
    from experiments.pamf_lora_main import independent_relative_map_source as source_run
    from experiments.pamf_r46_cuda_graph.graph import GraphCache

    rt, project, root = source_run.spec(runtime)
    if rt['run_id'] != source_run.STAGED_RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(source_run.GPUS[side]):
        raise ValueError('Expected the registered staged target worker')
    numerical_policy()
    source_run.frozen(root, side, rt['code_commit'])
    fit = read(root / side / 'fit.json')
    weight = torch.load(root / side / 'model.pt', map_location='cpu', weights_only=True)
    if weight['proof'] != fit:
        raise ValueError('Frozen own-domain model and fit proof differ')
    model = IndependentRelativeMap().cuda().eval().requires_grad_(False)
    model.load_state_dict(weight['state_dict'], strict=True)
    source, ids, _ = source_run.window.source_with_spawn_path(rt, side)
    reader = source_teacher(rt, side, differentiable=False)
    archive_paths(project)
    graph = GraphCache(lambda x: (model.restore(x).restored,), validator=source_run.archived.validate_complex)

    def decide(raw):
        iq = source_run.route.joint.as_complex(np.array(raw, copy=True))
        restored, = graph(iq)
        if restored.shape != iq.shape or not bool(restored.isfinite().all()):
            raise ValueError('Invalid native IQ output')
        logits = reader(restored)
        if logits.shape != (len(raw), CLASSES[side]) or not bool(logits.isfinite().all()):
            raise ValueError('Invalid fixed default-head result')
        return np.from_dlpack(logits.argmax(-1).to(torch.int16).cpu()).copy()

    sample = source_run.route.joint.source_io.packet_arrays(source, ids[:2], side)
    reference = decide(sample)
    repeated = decide(np.concatenate([sample] * (BATCH[side] // 2)))
    if not np.array_equal(np.tile(reference, BATCH[side] // 2), repeated):
        raise ValueError('Registered batch did not preserve legal no-query decisions')
    print('INDEPENDENT_FORMAL_NO_QUERY_SMOKE_PASS', side, flush=True)
    for _ in range(8):
        decide(sample[:1])
    times = []
    for _ in range(20):
        torch.cuda.synchronize()
        start = monotonic()
        decide(sample[:1])
        torch.cuda.synchronize()
        times.append((monotonic() - start) * 1.e3)
    out = root / 'formal' / side
    write(out / 'source-b1.json', dict(median_ms=float(np.median(times)), p95_ms=float(np.quantile(times, .95)),
                trials=len(times), scope='own source IQ through frozen recovery and default head'))
    started = monotonic()
    layout = (predict_lora if side == 'lora' else predict_wisig)(project, out, decide)
    write(out / 'predictions-frozen.json', dict(status='PREDICTIONS_FROZEN', count=COUNTS[side],
          views=list(VIEWS), target_truth_read=False, target_fitting=False, source_run=rt['run_id'],
          batch=BATCH[side], seconds=monotonic()-started, peak_cuda_bytes=torch.cuda.max_memory_allocated(),
          **layout))


def dispatch(runtime, rt, root, module, gpus, source_status):
    from experiments.pamf_lora_main.unified_phase_feedback_train import eligible_gpus, write_atomic

    state = root / 'state.json'
    source_state = read(state)
    if source_state['status'] != source_status + '_SCORED' or source_state['target_reads'] != 0:
        raise ValueError('Expected independently scored source predictions from the current fit')
    write_atomic(state, dict(status='WAITING_TARGET_GPU', target_truth_read=False, source=source_state))
    while not set(gpus.values()) <= eligible_gpus():
        sleep(30)
    jobs = {}
    for side, gpu in gpus.items():
        folder = root / 'formal' / side
        folder.mkdir(parents=True, exist_ok=False)
        environ = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1',
                       MKL_NUM_THREADS='2')
        with (folder / 'worker.log').open('x', encoding='utf-8') as log:
            jobs[side] = subprocess.Popen([sys.executable, '-u', '-m', module, 'target', str(runtime), side],
                                          env=environ, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    write_atomic(state, dict(status='TARGET_PREDICTING', target_truth_read=False, source=source_state,
                             workers={side: {'pid': job.pid, 'gpu': gpus[side]} for side, job in jobs.items()}))
    codes = {side: job.wait() for side, job in jobs.items()}
    if any(codes.values()):
        write_atomic(state, dict(status='TARGET_FAILED', target_truth_read=False, source=source_state, exit_codes=codes))
        raise RuntimeError('A registered target prediction worker failed')
    for side in gpus:
        frozen = read(root / 'formal' / side / 'predictions-frozen.json')
        if (frozen['status'], frozen['target_truth_read'], frozen['views'], frozen['count'], frozen['source_run']) != (
                'PREDICTIONS_FROZEN', False, list(VIEWS), COUNTS[side], rt['run_id']):
            raise ValueError('The target matrix did not freeze')
    write_atomic(state, dict(status='PREDICTIONS_FROZEN', run_id=rt['run_id'], target_truth_read=False,
                             source=source_state))


def require_target_freeze(root):
    state = read(root / 'state.json')
    if (state.get('status'), state.get('target_truth_read'), state.get('run_id')) != (
            'PREDICTIONS_FROZEN', False, root.name):
        raise ValueError('Both registered target matrices must freeze before accessing truth')
    for side, count in COUNTS.items():
        proof = read(root / 'formal' / side / 'predictions-frozen.json')
        if (proof['status'], proof['target_truth_read'], proof['count'], proof['views'], proof['source_run']) != (
                'PREDICTIONS_FROZEN', False, count, list(VIEWS), root.name):
            raise ValueError('Incomplete truth-blind formal evidence')
