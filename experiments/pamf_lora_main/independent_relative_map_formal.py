"""Frozen standalone recovery on the registered physical target packets."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
import multiprocessing
import os
from pathlib import Path
import shutil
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
    from experiments import pamf_lora_main

    archive = project / 'releases' / (FORMAL_ARCHIVE + '-release')
    # The fresh spawned interpreter may expose a namespace _NamespacePath,
    # before any of the source archive activation helpers normalize __path__.
    pamf_lora_main.__path__ = [*pamf_lora_main.__path__, str(archive / 'experiments' / 'pamf_lora_main')]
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


def predict_lora(project, root, decide, release, *, previous=None):
    from experiments.pamf_lora_main.dura_real_gain_packet_batches import packet_batches
    from experiments.pamf_lora_main.full_packet_views import native, target_contract
    from experiments.pamf_lora_main.w24_native_full_channel import channel_job

    target = project / 'releases' / LORA_REFERENCE
    target_contract(target)
    out = root / 'predictions'
    out.mkdir(exist_ok=False)
    # Spawn imports the caller's -m entry point before running the initializer.
    # The classifier archived above can move other releases ahead of this one.
    sys.path.insert(0, str(release))
    with ProcessPoolExecutor(max_workers=6, mp_context=multiprocessing.get_context('spawn'),
                             initializer=lora_renderer_init, initargs=(project,)) as pool:
        for receiver in TARGET:
            iq = native(target, receiver, 2000)
            for view in VIEWS:
                filename = f'{receiver}__{view}__fusion.npy'
                if previous is not None and (receiver, view) == (TARGET[0], 'clean'):
                    values = np.load(previous / 'predictions' / filename, allow_pickle=False)
                    save_decisions(out / filename, values, 'lora', 2000)
                    print('INDEPENDENT_FORMAL_REUSED', receiver, view, 2000, flush=True)
                    continue
                render = None if view == 'clean' else partial(channel_job, view, receiver, fast=True)
                values = np.concatenate([decide(wave) for wave in
                                         packet_batches(pool, iq, np.arange(2000), BATCH['lora'], render)])
                save_decisions(out / filename, values, 'lora', 2000)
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
    repaired = rt['run_id'] in source_run.TARGET_REPAIR_RUNS and side == 'lora'
    if (rt['run_id'] != source_run.STAGED_RUN and not repaired
            or os.environ.get('CUDA_VISIBLE_DEVICES') != str(source_run.GPUS[side])):
        raise ValueError('Expected the registered staged target worker')
    numerical_policy()
    original = project / 'runs' / source_run.STAGED_RUN if repaired else root
    original_runtime = (read(project / 'releases' / (original.name + '-release') / 'runtime.json')
                        if repaired else rt)
    source_run.frozen(original, side, original_runtime['code_commit'])
    fit = read(original / side / 'fit.json')
    weight = torch.load(original / side / 'model.pt', map_location='cpu', weights_only=True)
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
    if side == 'lora':
        layout = predict_lora(project, out, decide, Path(rt['release_root']),
                              previous=original / 'formal' / 'lora' if repaired else None)
    else:
        layout = predict_wisig(project, out, decide)
    write(out / 'predictions-frozen.json', dict(status='PREDICTIONS_FROZEN', count=COUNTS[side],
          views=list(VIEWS), target_truth_read=False, target_fitting=False, source_run=original.name,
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


def require_target_freeze(root, *, training_run=None):
    state = read(root / 'state.json')
    source = training_run or root.name
    if (state.get('status'), state.get('target_truth_read'), state.get('run_id')) != (
            'PREDICTIONS_FROZEN', False, root.name):
        raise ValueError('Both registered target matrices must freeze before accessing truth')
    if state.get('training_run', root.name) != source:
        raise ValueError('Frozen target matrices refer to different training')
    for side, count in COUNTS.items():
        proof = read(root / 'formal' / side / 'predictions-frozen.json')
        if (proof['status'], proof['target_truth_read'], proof['count'], proof['views'], proof['source_run']) != (
                'PREDICTIONS_FROZEN', False, count, list(VIEWS), source):
            raise ValueError('Incomplete truth-blind formal evidence')


def repair_lora(runtime, rt, project, root, module, gpu, original_run):
    """Reuse the fixed training and healthy WiSig predictions after LoRa spawn failure."""
    from experiments.pamf_lora_main.unified_phase_feedback_train import eligible_gpus, write_atomic

    original = project / 'runs' / original_run
    old = read(original / 'state.json')
    if (old.get('target_truth_read') is not False or old['source']['target_reads'] != 0
            or old['status'] not in ('TARGET_PREDICTING', 'TARGET_FAILED')):
        raise ValueError('Expected the original frozen training and broken truth-blind LoRa target process')
    if old['status'] == 'TARGET_PREDICTING' and (Path('/proc') / str(old['workers']['lora']['pid'])).exists():
        raise ValueError('The original LoRa worker is still present')
    if (original / 'formal' / 'lora' / 'predictions-frozen.json').exists():
        raise ValueError('The original LoRa prediction is already complete')
    log = (original / 'formal' / 'lora' / 'worker.log').read_text()
    if f'No module named {module}' not in log or 'INDEPENDENT_FORMAL_VIEW b200_2 clean 2000' not in log:
        raise ValueError('The registered LoRa spawn failure or reusable Clean evidence is absent')
    root.mkdir(exist_ok=False)
    state = root / 'state.json'
    write_atomic(state, dict(status='WAITING_TARGET_GPU', target_truth_read=False, training_run=original_run))
    while gpu not in eligible_gpus():
        sleep(30)
    lora = root / 'formal' / 'lora'
    lora.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='2')
    with (lora / 'worker.log').open('x', encoding='utf-8') as out:
        child = subprocess.Popen([sys.executable, '-u', '-m', module, 'target', str(runtime), 'lora'],
                                 env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
    write_atomic(state, dict(status='TARGET_PREDICTING', training_run=original_run, target_truth_read=False,
                             workers={'lora': {'pid': child.pid, 'gpu': gpu}}))
    if child.wait():
        write_atomic(state, dict(status='TARGET_FAILED', training_run=original_run, target_truth_read=False))
        raise RuntimeError('The LoRa replacement target worker failed')
    wisig = original / 'formal' / 'wisig'
    manifest = wisig / 'predictions-frozen.json'
    while not manifest.is_file():
        orig_state = read(original / 'state.json')
        if orig_state['status'] == 'TARGET_FAILED':
            raise RuntimeError('The original WiSig prediction exited without freezing')
        sleep(30)
    proof = read(manifest)
    if (proof['status'], proof['target_truth_read'], proof['count'], proof['views'], proof['source_run']) != (
            'PREDICTIONS_FROZEN', False, COUNTS['wisig'], list(VIEWS), original_run):
        raise ValueError('The original WiSig prediction manifest is incompatible')
    merged = root / 'formal' / 'wisig'
    merged.mkdir(exist_ok=False)
    for file in ('source-b1.json', 'physical_ids.npy', *(view + '.prediction.npy' for view in VIEWS),
                 'predictions-frozen.json'):
        shutil.copyfile(wisig / file, merged / file)
    write_atomic(state, dict(status='PREDICTIONS_FROZEN', run_id=rt['run_id'], training_run=original_run,
                             target_truth_read=False, source=old['source']))
