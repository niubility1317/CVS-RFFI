"""Fit and screen a shared short-time restoration network using source U IQ."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, tensor
from experiments.pamf_lora_main import unified_input_restorer_screen as prior
from experiments.pamf_lora_main import unified_packet_selector_screen as selector
from experiments.pamf_lora_main import unified_phase_feedback_source_probe as probe
from experiments.pamf_lora_main import unified_phase_feedback_train as training
from experiments.pamf_lora_main.data import VIEWS
from experiments.pamf_lora_main.dura_real_gain_fit import as_complex
from experiments.pamf_lora_main.shared_practical_pairs_run import teacher_kl
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher
from experiments.pamf_lora_main.unified_window_restorer import UnifiedWindowRestorer


MODULE = 'experiments.pamf_lora_main.unified_window_restorer_screen'
RUN = '20261130-phase1-unified-window-restorer-source-s2026113191-r02'
SEED, STEPS, FIT_COUNT, SCREEN_COUNT = 2026113191, 800, 1536, 128
GPUS = {'lora': 3}
BATCH = {'lora': 4, 'wisig': 32}
BRANCHES = ('fused', 'amplitude', 'phase')


def earlier_panels(ids):
    earlier_fit, first = prior.partition(ids)
    second = prior.fresh_screen(ids, earlier_fit, first)
    third = prior.fresh_screen(ids, earlier_fit, first, second, seed=prior.SEED + 5)
    past = np.concatenate((prior.prior_diagnostic_ids(ids), earlier_fit, first, second, third))
    remaining = ids[~np.isin(ids, past)]
    first_selector = np.random.default_rng(2026113163).choice(remaining, 384, replace=False)
    segmented_fit, segmented_screen = selector.partition(ids)
    measurement = prior.measurement_screen_ids(ids, earlier_fit, first)
    return np.concatenate((past, first_selector, segmented_fit, segmented_screen, measurement))


def partition(ids):
    unused = ids[~np.isin(ids, earlier_panels(ids))]
    chosen = np.random.default_rng(SEED + 1).choice(unused, FIT_COUNT + SCREEN_COUNT, replace=False)
    return chosen[:FIT_COUNT], chosen[FIT_COUNT:]


def source_with_spawn_path(rt, dataset):
    spawn_imports = sys.path.copy()
    source, ids = training.source.source_data(rt, dataset)
    if dataset == 'lora':
        from leo_practical import channel
        spawn_imports.insert(0, str(Path(channel.__file__).resolve().parents[1]))
    return source, ids, spawn_imports


def simulate_batches(batches, dataset, spawn_imports, *, simulate=probe.practical_observations):
    if dataset != 'lora':
        return [simulate(packets, ids, dataset, scene) for packets, ids, scene in batches]
    parent_imports = sys.path.copy()
    try:
        # Spawn must import this release's runner before resolving the frozen simulator.
        if spawn_imports is not None:
            sys.path[:] = spawn_imports
        with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn')) as pool:
            jobs = [pool.submit(simulate, packets, ids, dataset, scene)
                    for packets, ids, scene in batches]
            return [job.result() for job in jobs]
    finally:
        sys.path[:] = parent_imports


def fit_observations(packets, ids, dataset, *, spawn_imports=None):
    practical = VIEWS[1:]
    parts = [slice(i, None, len(practical)) for i in range(len(practical))]
    batches = [(packets[part], ids[part], scene) for part, scene in zip(parts, practical, strict=True)]
    observed = np.empty_like(packets)
    for part, signal in zip(parts, simulate_batches(batches, dataset, spawn_imports), strict=True):
        observed[part] = signal
    return observed


def source_loss(model, teacher, ref, values, target):
    power = ref.abs().square().mean(-1).clamp_min(1.e-8)
    output, preserved = model(torch.cat((values, ref))).chunk(2)
    output_logits, preserved_logits = teacher(torch.cat((output, preserved))).chunk(2)
    return (teacher_kl(target, output_logits) + .5 * teacher_kl(target, preserved_logits)
            + .1 * training.squared_error(output, ref, power)
            + 1.5 * training.squared_error(preserved, ref, power))


def acceptance(views):
    def net(view):
        row = views[view]['window/fused']['all']
        return row['recovered'] - row['lost']
    return net('practical_low_urban') >= 3 and net('practical_high') >= 0 and net('clean') >= -1


def worker(runtime, dataset):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[dataset]):
        raise ValueError('Expected the registered short-time source worker')
    job_started = time.monotonic()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    source, ids, spawn_imports = source_with_spawn_path(rt, dataset)
    fit_ids, screen_ids = partition(np.asarray(ids))
    packets = prior.packet_arrays(source, fit_ids, dataset)
    simulated = fit_observations(packets, fit_ids, dataset, spawn_imports=spawn_imports)
    batch = BATCH[dataset]
    teacher = source_teacher(rt, dataset)
    clean, observed = prior.unit_iq(packets), as_complex(simulated)
    with torch.no_grad():
        clean_logits = torch.cat([teacher(part) for part in clean.split(batch)])
    torch.manual_seed(SEED)
    model = UnifiedWindowRestorer().to(clean.device)
    rng = np.random.default_rng(SEED + 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3.e-4, weight_decay=1.e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=3.e-5)
    started = time.monotonic()
    for step in range(1, STEPS + 1):
        indices = tensor(rng.choice(FIT_COUNT, batch, replace=False).astype(np.int64, copy=False), clean.device)
        optimizer.zero_grad(set_to_none=True)
        loss = source_loss(model, teacher, clean[indices], observed[indices], clean_logits[indices])
        if not bool(loss.isfinite()):
            raise FloatingPointError('Short-time source loss is nonfinite')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if step == 1:
            for head in (model.gain, model.phase):
                grad = head.weight.grad
                if grad is None or not bool(grad.abs().amax() > 0):
                    raise FloatingPointError('Both short-time correction heads require source gradients')
            print('UNIFIED_WINDOW_REAL_SOURCE_SMOKE', dataset, 'PASS', flush=True)
        optimizer.step()
        schedule.step()
        if step == 1 or step % 100 == 0:
            print('UNIFIED_WINDOW_SOURCE_STEP', dataset, step, float(loss.detach()), flush=True)

    torch.cuda.synchronize()
    root = Path(rt['run_root']) / dataset
    proof = dict(status='SOURCE_FROZEN', dataset=dataset, architecture=type(model).__name__,
                 code_commit=rt['code_commit'], seed=SEED, steps=STEPS, batch=batch,
                 fit_source_u=FIT_COUNT, disjoint_screen_source_u=SCREEN_COUNT,
                 soft_clean_teacher=True, F_trained=False, source_tx_reads=0, source_v_reads=0, target_reads=0,
                 parameters=sum(p.numel() for p in model.parameters()), peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                 setup_seconds=started - job_started, training_seconds=time.monotonic() - started)
    model.eval().requires_grad_(False)
    with (root / 'model.pt').open('xb') as f:
        torch.save(dict(proof=proof, model=model.state_dict()), f)
    training.write_atomic(root / 'fit.json', proof)
    screen_started = time.monotonic()
    packets = prior.packet_arrays(source, screen_ids, dataset)
    ref = prior.unit_iq(packets)
    views = {}
    with torch.no_grad():
        for view in ('clean', *probe.PRACTICAL):
            values = ref if view == 'clean' else as_complex(
                probe.practical_observations(packets, screen_ids, dataset, view))
            views[view] = probe.measure({'window': model}, teacher, ref, values, batch, branches=BRANCHES)
    result = dict(status='SOURCE_SCREENED', dataset=dataset, packets=SCREEN_COUNT, source_role='U_s',
                  training_commit=rt['code_commit'], source_tx_reads=0, source_v_reads=0, target_reads=0,
                  observable='agreement with the same clean frozen default head',
                  passes=acceptance(views), screen_seconds=time.monotonic() - screen_started, views=views)
    training.write_atomic(root / 'screen.json', result)
    print('UNIFIED_WINDOW_SOURCE_SCREENED', dataset, result['passes'], flush=True)


def run_workers(runtime, *, run, module, gpus):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != run or root != project / 'runs' / run:
        raise ValueError('Expected an immutable short-time source root')
    if not set(gpus.values()) <= training.eligible_gpus():
        raise ValueError('A registered GPU lacks the free memory for the short-time source run')
    root.mkdir(exist_ok=False)
    jobs = {}
    for dataset, gpu in gpus.items():
        folder = root / dataset
        folder.mkdir()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2',
                   OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
        with (folder / 'worker.log').open('x', encoding='utf-8') as log:
            command = [sys.executable, '-u', '-m', module, 'worker', str(runtime), dataset]
            jobs[dataset] = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL,
                                             stdout=log, stderr=subprocess.STDOUT)
    state = root / 'state.json'
    training.write_atomic(state, dict(status='RUNNING', workers={name: job.pid for name, job in jobs.items()}))
    exit_codes = {name: job.wait() for name, job in jobs.items()}
    if any(exit_codes.values()):
        training.write_atomic(state, dict(status='FAILED', exit_codes=exit_codes))
        raise RuntimeError('At least one short-time source worker failed')
    return root


def dispatch(runtime, *, run=RUN, module=MODULE, gpus=GPUS):
    root = run_workers(runtime, run=run, module=module, gpus=gpus)
    results = [read(root / name / 'screen.json') for name in gpus]
    if any(row['status'] != 'SOURCE_SCREENED' for row in results):
        raise ValueError('Short-time source screens are incomplete')
    training.write_atomic(root / 'state.json', dict(status='COMPLETE', source_screen_pass=all(row['passes'] for row in results)))


def publish(repo, output, context, ssh_config, *, run=RUN, module=MODULE):
    from experiments.pamf_lora_main.publish import release, release_commit

    ctx = read(context)
    rt = {key: ctx[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    rt.update(run_id=run, runner=module, code_commit=release_commit(repo),
              release_root=str(project / 'releases' / (run + '-release')), run_root=str(project / 'runs' / run))
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker'):
        command = actions.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name == 'worker':
            command.add_argument('dataset', choices=tuple(GPUS))
    command = actions.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        command.add_argument('--' + name, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    {'dispatch': dispatch, 'worker': worker, 'publish': publish}[action](**args)
