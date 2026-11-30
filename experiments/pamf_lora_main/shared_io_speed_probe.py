"""Measure source-only I/O and scheduling changes using the registered frozen checkpoints."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import islice
import os
from pathlib import Path, PurePosixPath
from statistics import median
import subprocess
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_distilled_train as training
from experiments.pamf_lora_main import shared_practical_urban_run as teacher_path
from experiments.pamf_lora_main import shared_retrain_pair as fresh
from experiments.pamf_lora_main import shared_scratch_formal as formal
from experiments.pamf_lora_main.dura_real_gain_fit import LORA_ACTION, WISIG_PARENT
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus


RUN = '20261130-phase1-shared-io-speed-s2026113019-r01'
BATCH_RUN = '20261130-phase1-shared-batch-speed-s2026113019-r01'
MODULE = 'experiments.pamf_lora_main.shared_io_speed_probe'
VARIANT, CPU_WORKERS, GPU = 'innovation', 4, 7
DATASETS = ('lora', 'wisig')


def legacy_bridge(signal):
    values = signal.detach().contiguous().view(torch.float32).tolist()
    return np.asarray(values, dtype=np.float32).view(np.complex64)


def lora_batches(channel, view, receiver, raw, pool):
    """Diagnostic prefetch path retained for reproducing its original measurement."""
    offsets = iter(range(0, len(raw), formal.LORA_BATCH))
    if view == 'clean':
        yield from (raw[start:start+formal.LORA_BATCH] for start in offsets)
        return

    simulate = partial(channel, view, receiver)

    def submit(start):
        return pool.map(simulate, enumerate(raw[start:start+formal.LORA_BATCH], start=start))

    pending = deque(submit(start) for start in islice(offsets, 4))
    while pending:
        batch = pending.popleft()
        start = next(offsets, None)
        if start is not None:
            pending.append(submit(start))
        yield np.stack(list(batch))


def paired_times(reference, optimized, repeats):
    paths = (reference, optimized)
    times = [[], []]
    for iteration in range(repeats + 2):
        for route in (iteration % 2, 1 - iteration % 2):
            torch.cuda.synchronize()
            start = perf_counter()
            paths[route]()
            torch.cuda.synchronize()
            if iteration >= 2:
                times[route].append(1000 * (perf_counter() - start))
    return {name: dict(median_ms=median(samples), samples_ms=samples)
            for name, samples in zip(('reference', 'optimized'), times, strict=True)}


def worker(runtime, dataset):
    rt = read(runtime)
    if rt['run_id'] not in (RUN, BATCH_RUN) or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPU):
        raise ValueError('Expected the registered source speed worker and GPU')
    project, root = Path(rt['project']), Path(rt['run_root'])
    with fresh.train_scope(VARIANT):
        source, ids, expert, reader = training.setup_training(rt, dataset)
    with fresh.formal_scope(VARIANT):
        model = formal.load_candidate(project, dataset).train().requires_grad_(True)

    batch = fresh.MODELS[VARIANT][2][dataset]
    raw = training.as_complex(source[np.asarray(ids[:batch])])
    generator = torch.Generator(device=raw.device).manual_seed(fresh.SEED + 1)
    clean, observed, _, _ = training.source_pair(raw, generator)
    if rt['run_id'] == BATCH_RUN:
        result = measure_batches(dataset, source, ids, model, expert, reader, clean, observed)
        write(root/f'{dataset}.json', result)
        return

    accepted_total = torch.zeros((), device=raw.device, dtype=torch.int64)
    kept_total = torch.zeros_like(accepted_total)

    def step(old_io):
        model.zero_grad(set_to_none=True)
        bridge = legacy_bridge if old_io else teacher_path.lora_cpu_iq
        with patch.object(teacher_path, 'lora_cpu_iq', bridge):
            loss, accepted, kept = training.objective(model, expert, reader, clean, observed)
        if old_io:
            int(kept)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if not torch.isfinite(loss) or not torch.isfinite(norm):
            raise FloatingPointError('Expected a finite source training replay')
        if old_io:
            int(accepted)
        else:
            accepted_total.add_(accepted)
            kept_total.add_(kept)
        return loss.detach(), accepted, kept

    old_step = step(True)
    old_gradients = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]
    for value, expected in zip(step(False), old_step, strict=True):
        torch.testing.assert_close(value, expected, rtol=0, atol=0)
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    for value, expected in zip(gradients, old_gradients, strict=True):
        torch.testing.assert_close(value, expected, rtol=1e-5, atol=2e-6)
    print('IO_SPEED_REAL_CHECKPOINT_SOURCE_SMOKE', dataset, 'PASS', flush=True)
    train = paired_times(lambda: step(True), lambda: step(False), 16)

    model.eval().requires_grad_(False)

    @torch.no_grad()
    def predict(packets):
        output = model(training.as_complex(packets))
        return np.asarray(reader(output).argmax(1).cpu().tolist(), dtype=np.int16)

    benchmark = dict(status='MEASURED', dataset=dataset, gpu=torch.cuda.get_device_name(), target_reads=0,
                     train_batch=batch, train_step=train, exact_loss_and_counts=True,
                     gradient_rtol=1e-5, gradient_atol=2e-6)
    if dataset == 'lora':
        from experiments.pamf_lora_main.w24_native_full import channel_job

        samples = np.stack([teacher_path.complex_packet(source[int(index)], 8192) for index in ids[:64]])
        view, receiver = 'practical_low_urban', 'b200_2'
        with ThreadPoolExecutor(max_workers=CPU_WORKERS) as pool:
            def reference():
                with patch.object(teacher_path, 'lora_cpu_iq', legacy_bridge):
                    observed = formal.threaded_views(channel_job, view, receiver, samples, CPU_WORKERS)
                    return np.concatenate([predict(observed[i:i+formal.LORA_BATCH])
                                           for i in range(0, len(observed), formal.LORA_BATCH)])

            def optimized():
                batches = lora_batches(channel_job, view, receiver, samples, pool)
                return np.concatenate([predict(packets) for packets in batches])

            stream = lora_batches(channel_job, view, receiver, samples, pool)
            np.testing.assert_array_equal(np.concatenate(list(stream)),
                                          formal.threaded_views(channel_job, view, receiver, samples, CPU_WORKERS))
            np.testing.assert_array_equal(optimized(), reference())
            benchmark['low_urban_64'] = paired_times(reference, optimized, 5)
        benchmark.update(exact_practical_iq=True, exact_default_head_predictions=True)

    write(root/f'{dataset}.json', benchmark)


def measure_batches(dataset, source, ids, model, expert, reader, clean, observed):
    def training_step(join):
        model.zero_grad(set_to_none=True)
        loss, accepted, kept = training.objective(model, expert, reader, clean, observed, batch_pair=join)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        return loss.detach(), accepted, kept

    baseline = training_step(False)
    base_grad = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]
    candidate = training_step(True)
    joint_grad = [p.grad for p in model.parameters() if p.grad is not None]
    finite = all(bool(torch.isfinite(value)) for value in (baseline[0], candidate[0]))
    objective_pass = bool(torch.isclose(candidate[0], baseline[0], rtol=1e-5, atol=2e-6))
    counts_equal = all(torch.equal(x, y) for x, y in zip(baseline[1:], candidate[1:], strict=True))
    grad_pass = all(torch.allclose(x, y, rtol=1e-4, atol=1e-5)
                    for x, y in zip(base_grad, joint_grad, strict=True))
    print('BATCH_SPEED_REAL_CHECKPOINT_SOURCE_SMOKE', dataset, finite, counts_equal, flush=True)
    if not finite:
        raise FloatingPointError('Expected finite paired source training losses')
    training_result = dict(objective_delta=float(candidate[0]-baseline[0]), counts_equal=counts_equal,
                           gradient_pass=grad_pass, gradient_max_abs=max(float((x-y).abs().max())
                           for x, y in zip(base_grad, joint_grad, strict=True)),
                           parity_pass=objective_pass and counts_equal and grad_pass)
    training_result['time'] = paired_times(lambda: training_step(False), lambda: training_step(True), 12)
    model.zero_grad(set_to_none=True)
    model.eval().requires_grad_(False)

    if dataset == 'lora':
        from experiments.pamf_lora_main.w24_native_full import channel_job

        raw = np.stack([teacher_path.complex_packet(source[int(index)], 8192) for index in ids[:64]])
        samples = formal.threaded_views(channel_job, 'practical_low_urban', 'b200_2', raw, CPU_WORKERS)
        default, sizes = formal.LORA_BATCH, (8, 16)
    else:
        raw = training.as_complex(source[np.asarray(ids[:272])])
        generator = torch.Generator(device=raw.device).manual_seed(fresh.SEED + 1)
        _, signal, _, _ = training.source_pair(raw, generator)
        samples = np.from_dlpack(torch.view_as_real(signal).transpose(1, 2).contiguous().cpu())
        default, sizes = formal.WISIG_BATCH, (64, 128)

    @torch.no_grad()
    def predict(batch):
        results = []
        for start in range(0, len(samples), batch):
            signal = training.as_complex(samples[start:start+batch])
            logits = reader(model(signal))
            results.extend(logits.argmax(1).cpu().tolist())
        return np.asarray(results, dtype=np.int16)

    expected = predict(default)
    predictions = {}
    for size in sizes:
        torch.cuda.reset_peak_memory_stats()
        actual = predict(size)
        np.testing.assert_equal(actual.shape, expected.shape)
        predictions[str(size)] = dict(changed_predictions=int((actual != expected).sum()),
                                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                      time=paired_times(lambda: predict(default), lambda: predict(size), 5))
    return dict(status='MEASURED', dataset=dataset, gpu=torch.cuda.get_device_name(), target_reads=0,
                train_batch=len(clean), joint_training=training_result,
                prediction_default_batch=default, prediction_packets=len(samples), predictions=predictions)


def dispatch(runtime):
    rt = read(runtime)
    root = Path(rt['run_root'])
    run_id = rt['run_id']
    if run_id not in (RUN, BATCH_RUN) or root != Path(rt['project'])/'runs'/run_id or GPU not in free_gpus():
        raise ValueError('Expected this diagnostic run and a GPU with sufficient memory')
    root.mkdir(exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(GPU), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    try:
        for dataset in DATASETS:
            with (root/f'{dataset}.log').open('x', encoding='utf-8') as log:
                job = subprocess.Popen([rt['python'], '-u', '-m', MODULE, 'worker', str(runtime), dataset],
                    env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                write(root/'state.json', dict(status='RUNNING', dataset=dataset, worker=job.pid,
                                             gpu=GPU, target_reads=0), exclusive=False)
                if job.wait():
                    raise RuntimeError(f'Source speed replay failed for {dataset}')
        write(root/'state.json', dict(status='MEASURED', datasets=list(DATASETS), target_reads=0), exclusive=False)
    except Exception as error:
        write(root/'state.json', dict(status='FAILED', error=str(error), target_reads=0), exclusive=False)
        raise


def publish(repo, output, context, ssh_config, probe):
    from experiments.pamf_lora_main.publish import release, release_commit

    ctx = read(context)
    rt = {key: ctx[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    run_id = RUN if probe == 'io' else BATCH_RUN
    rt.update(run_id=run_id, runner=MODULE, code_commit=release_commit(repo),
              release_root=str(releases/f'{run_id}-release'), run_root=str(runs/run_id),
              external_releases=[str(runs/fresh.run_id(VARIANT, 'train')), str(runs/training.base.LORA_GAIN),
                                 str(runs/LORA_ACTION), str(runs/training.base.WISIG_CACHE),
                                 str(runs/WISIG_PARENT), str(releases/training.base.REFERENCE)])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('dispatch').add_argument('runtime', type=Path)
    task = actions.add_parser('worker')
    task.add_argument('runtime', type=Path)
    task.add_argument('dataset', choices=DATASETS)
    task = actions.add_parser('publish')
    task.add_argument('--probe', choices=('io', 'batch'), default='io')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        task.add_argument('--'+field, type=Path, required=True)
    args = vars(parser.parse_args())
    {'dispatch': dispatch, 'worker': worker, 'publish': publish}[args.pop('action')](**args)


if __name__ == '__main__':
    main()
