"""Compare the exact source-only training and pilot forward paths on one GPU."""

import argparse
import importlib.util
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_spectral_retention as current
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus


RUN = '20261130-phase1-shared-spectral-speed-s2026113031-r02'
MODULE = 'experiments.pamf_lora_main.shared_spectral_speed_probe'
REPETITIONS, WARMUP = 20, 3
GRAD_RTOL, GRAD_ATOL = 1e-5, 2e-6


def archived_module(project, stem):
    path = project/'releases'/f'{current.RUN}-release'/'experiments'/'pamf_lora_main'/f'{stem}.py'
    spec = importlib.util.spec_from_file_location(f'archived_{stem}', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def paired_times(reference, faster):
    paths = (reference, faster)
    times = [[], []]
    for index in range(REPETITIONS + WARMUP):
        for route in (index % 2, 1-index % 2):
            torch.cuda.synchronize()
            start = time.perf_counter()
            paths[route]()
            torch.cuda.synchronize()
            if index >= WARMUP:
                times[route].append(1000 * (time.perf_counter() - start))

    def stats(values):
        return dict(median_ms=float(np.median(values)), p95_ms=float(np.quantile(values, .95)), samples_ms=values)

    return dict(archived=stats(times[0]), optimized=stats(times[1]))


def worker(runtime, dataset):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(rt['gpu']):
        raise ValueError('Expected the registered source-only probe')
    project = Path(rt['project'])
    old = archived_module(project, 'shared_spectral_retention')
    old_pilot = archived_module(project, 'shared_trajectory_pilot_predict')
    packets, ids = current.source.source_data(rt, dataset)
    reference = old.experts(rt, dataset)
    optimized = current.experts(rt, dataset)
    teacher = current.source_teacher(rt, dataset)

    train_batch = current.BATCH[dataset]
    _, classes, score_batch = current.pilot.ROWS[dataset]
    source_np = packets[np.asarray(ids[:max(train_batch, score_batch)])]
    device = current.DEVICE
    raw = current.as_complex(source_np[:train_batch])
    rng = torch.Generator(device=device).manual_seed(current.SIM_SEED)
    clean = raw / current.packet_scale(raw)
    first, second = (current.source_pair(raw, rng)[1] for _ in range(2))
    train_root = project/'runs'/current.RUN
    if read(train_root/'state.json')['status'] != 'SOURCE_FROZEN':
        raise ValueError('Expected both fixed source weights')
    checkpoint = torch.load(train_root/dataset/'model.pt', map_location=device, weights_only=True)
    if any(checkpoint['proof'].get(k) != v for k, v in current.fixed_proof(dataset).items()):
        raise ValueError('Expected the registered fixed source weights')
    fitted = current.SpectralRetention().to(device)
    fitted.load_state_dict(checkpoint['model'], strict=True)

    def step(module, branches):
        fitted.zero_grad(set_to_none=True)
        loss, counts = module.objective(fitted, branches, teacher, clean, first, second)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(fitted.parameters(), 1., error_if_nonfinite=True)
        return loss.detach(), counts

    with torch.no_grad():
        for before, after in zip(reference(raw), optimized(raw), strict=True):
            torch.testing.assert_close(before, after, rtol=0, atol=0)
    ref_loss, ref_counts = step(old, reference)
    ref_gradient = [p.grad.detach().clone() for p in fitted.parameters()]
    repeat_loss, repeat_counts = step(old, reference)
    torch.testing.assert_close(ref_loss, repeat_loss, rtol=0, atol=0)
    if ref_counts != repeat_counts:
        raise ValueError('Reference path source coverage is not repeatable')
    repeated_difference = max(float((before - parameter.grad).abs().max())
                              for before, parameter in zip(ref_gradient, fitted.parameters(), strict=True))
    new_loss, new_counts = step(current, optimized)
    torch.testing.assert_close(ref_loss, new_loss, rtol=0, atol=0)
    if tuple(new_counts.tolist()) != ref_counts:
        raise ValueError('Changed source coverage during optimization')
    for before, parameter in zip(ref_gradient, fitted.parameters(), strict=True):
        torch.testing.assert_close(before, parameter.grad, rtol=GRAD_RTOL, atol=GRAD_ATOL)
    optimized_difference = max(float((before - parameter.grad).abs().max())
                               for before, parameter in zip(ref_gradient, fitted.parameters(), strict=True))

    def restorer(branches):
        def restore(received, *, return_trajectory=False):
            anchor, proposal = branches(received)
            final = fitted(received, anchor, proposal)
            return dict(raw=received, anchor=anchor, proposal=proposal, final=final) if return_trajectory else final
        return restore

    print('SPECTRAL_SPEED_SOURCE_TRAIN_PARITY', dataset, 'PASS', flush=True)
    training = paired_times(lambda: step(old, reference), lambda: step(current, optimized))
    old_pilot.EXIT_MODES = current.EXITS
    before_model, after_model = restorer(reference), restorer(optimized)
    with torch.no_grad(), current.screening_scope(rt):
        def before():
            return old_pilot.decide(source_np[:score_batch], before_model, teacher, classes)

        def after():
            return current.pilot.decide(source_np[:score_batch], after_model, teacher, classes)

        np.testing.assert_array_equal(before(), after())
        print('SPECTRAL_SPEED_SOURCE_PILOT_PARITY', dataset, 'PASS', flush=True)
        prediction = paired_times(before, after)

    out = Path(rt['run_root'])
    write(out/f'{dataset}.json', dict(dataset=dataset, gpu=torch.cuda.get_device_name(), physical_gpu=rt['gpu'],
          train_batch=train_batch, prediction_batch=score_batch, repetitions=REPETITIONS, warmup=WARMUP,
          exact_waveform_loss_counts_and_predictions=True, target_reads=0,
          fp32_gradient=dict(rtol=GRAD_RTOL, atol=GRAD_ATOL, repeated_reference_max_abs=repeated_difference,
                             optimized_max_abs=optimized_difference),
          training_forward_backward_clip=training, prediction_default_head=prediction))


def dispatch(runtime):
    rt = read(runtime)
    root = Path(rt['run_root'])
    if rt['run_id'] != RUN or root != Path(rt['project'])/'runs'/RUN or rt['gpu'] not in free_gpus():
        raise ValueError('Expected the registered run and a ready GPU')
    root.mkdir(exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rt['gpu']), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    try:
        for dataset in current.BATCH:
            with (root/f'{dataset}.log').open('x', encoding='utf-8') as log:
                job = subprocess.Popen([rt['python'], '-u', '-m', MODULE, 'worker', str(runtime), dataset],
                    env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                write(root/'state.json', dict(status='RUNNING', dataset=dataset, worker=job.pid,
                    gpu=rt['gpu'], target_reads=0), exclusive=False)
                if job.wait():
                    raise RuntimeError(f'{dataset} benchmark worker failed')
        write(root/'state.json', dict(status='MEASURED', target_reads=0), exclusive=False)
    except Exception as error:
        write(root/'state.json', dict(status='FAILED', error=str(error), target_reads=0), exclusive=False)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker'):
        args = actions.add_parser(name)
        args.add_argument('runtime', type=Path)
        if name == 'worker':
            args.add_argument('dataset', choices=tuple(current.BATCH))
    values = vars(parser.parse_args())
    {'dispatch': dispatch, 'worker': worker}[values.pop('action')](**values)
