"""B1 source-only timing of frozen scratch restorers and matched baselines."""
import argparse
import importlib
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time
from time import perf_counter

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, as_complex
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus
from experiments.pamf_lora_main.dura_real_gain_scratch_formal import (
    RUNS as FORMAL, TRAIN, load_checkpoint, restore_lora, wait_for_source,
)
from experiments.pamf_restoration.models import complex_iq, pair

RUNS = {'lora': '20261129-phase1-lora-scratch-b1-s2026114801-r01',
        'wisig': '20261129-phase1-wisig-scratch-b1-s2026114809-r01'}
GPUS = {'lora': 1, 'wisig': 6}


def unique_parameters(*modules):
    seen, result = set(), 0
    for module in modules:
        for parameter in module.parameters():
            if id(parameter) not in seen:
                seen.add(id(parameter))
                result += parameter.numel()
    return result


@torch.no_grad()
def lora_parts(rt, checkpoint_loader=load_checkpoint):
    from experiments.pamf_lora_main import dura_real_gain_lora_probe_action as base
    joint, native, old, contract, reader, _, baseline, old_r17 = base.boot(rt)
    del old_r17
    from experiments.pamf_lora_main.dura_real_gain_scratch import LoRaScratchFusion
    from experiments.pamf_lora_main.w24_native_spectral_innovation import SpectralInnovation
    anchor = native.task_model(None, DEVICE)
    anchor.core.innovation = SpectralInnovation(phase_aware=True).to(DEVICE)
    model = LoRaScratchFusion(anchor).to(DEVICE).eval().requires_grad_(False)
    model.load_state_dict(checkpoint_loader(rt['project'], 'lora'), strict=True)
    raw = as_complex(joint.source_role(Path(old['source_root']), contract, 'U_s')[0][:1])

    def execute(name, with_reader):
        wave = restore_lora(model if name == 'scratch' else baseline.model, raw)
        if with_reader:
            iq = np.asarray(wave.contiguous().view(torch.float32).tolist(), dtype=np.float32).view(np.complex64)
            return joint.classify_aperture(reader, joint.received_aperture(iq, DEVICE))
        return wave
    return execute, dict(scratch_G=unique_parameters(model), baseline_G=unique_parameters(baseline.model),
                         scratch_G_plus_F=unique_parameters(model, reader), reader=unique_parameters(reader))


@torch.no_grad()
def wisig_parts(rt, checkpoint_loader=load_checkpoint):
    from experiments.cric_dura_comparison.bootstrap import numerical_policy
    from experiments.pamf_lora_main.dura_real_gain_fit import wisig_models
    from experiments.pamf_lora_main.dura_real_gain_wisig_dura_screen import load_dura
    numerical_policy()
    project = Path(rt['project'])
    baseline = load_dura(project)
    from experiments.pamf_lora_main.dura_real_gain_scratch import WiSigScratchFusion
    source, indices, old_r17 = wisig_models(project, rt['frozen_sources'])
    del old_r17
    original = importlib.import_module('experiments.pamf_unrolled_restore.wisig_anchored_window_source')
    config = read(project/'releases/20261125-phase1-wisig-native-fir-source-m4-r01-release/runtime.json')
    reader = original.tri.reader_factory(config).eval().requires_grad_(False)
    model = WiSigScratchFusion().to(DEVICE).eval().requires_grad_(False)
    model.load_state_dict(checkpoint_loader(project, 'wisig'), strict=True)
    raw = as_complex(source[indices[:1]])

    def execute(name, with_reader):
        wave = model(raw) if name == 'scratch' else complex_iq(baseline(pair(raw))[0].clone())
        return original.classify(reader, wave).argmax(1).cpu().tolist() if with_reader else wave
    return execute, dict(scratch_G=unique_parameters(model), baseline_G=unique_parameters(baseline.pipeline.model),
                         scratch_G_plus_F=unique_parameters(model, reader), reader=unique_parameters(reader))


@torch.no_grad()
def bench(rt, *, runs=RUNS, checkpoint_loader=load_checkpoint):
    dataset = rt['dataset']
    if dataset not in runs or rt['run_id'] != runs[dataset]:
        raise ValueError('Unexpected benchmark run')
    execute, counts = (lora_parts if dataset == 'lora' else wisig_parts)(rt, checkpoint_loader=checkpoint_loader)
    order = [(name, flag) for name in ('baseline', 'scratch') for flag in (False, True)]
    for _ in range(12):
        for name, flag in order:
            execute(name, flag)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = {f'{name}/{"G+F" if flag else "G"}': [] for name, flag in order}
    for step in range(40):
        for name, flag in (order if step % 2 == 0 else reversed(order)):
            torch.cuda.synchronize()
            start = perf_counter()
            execute(name, flag)
            torch.cuda.synchronize()
            times[f'{name}/{"G+F" if flag else "G"}'].append(1000*(perf_counter()-start))
    result = dict(status='BENCHMARKED', dataset=dataset, source='one lawful source U packet',
        target_reads=0, precision='FP32 TF32off', warmups=12, trials=40,
        timing_scope='synchronized wall time, GPU input preloaded; G+F includes actual CPU aperture where applicable and fixed classifier; other workloads may share GPU',
        latency_ms={key: dict(median=float(np.median(value)), p95=float(np.quantile(value, .95)))
                    for key, value in times.items()}, unique_parameter_counts=counts,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
    write(Path(rt['run_root'])/'b1.json', result)


def dispatch(runtime):
    rt = read(runtime)
    dataset = rt['dataset']
    if dataset not in RUNS or rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected benchmark run')
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    try:
        wait_for_source(rt, root)
        formal = Path(rt['project'])/'runs'/FORMAL[dataset]/'state.json'
        while True:
            state = read(formal)
            if state['status'] == 'PREDICTIONS_FROZEN':
                break
            if state['status'] not in ('WAIT_SOURCE', 'PREDICT'):
                raise RuntimeError(f"Formal prediction ended unexpectedly: {state['status']}")
            write(root/'state.json', dict(status='WAIT_FORMAL', formal_run=FORMAL[dataset]), exclusive=False)
            time.sleep(30)
        gpu = GPUS[dataset]
        while gpu not in free_gpus():
            write(root/'state.json', dict(status='WAIT_GPU', gpu=gpu), exclusive=False)
            time.sleep(30)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
        with (root/'bench.log').open('x', encoding='utf-8') as log:
            proc = subprocess.Popen([sys.executable, '-u', '-m', __spec__.name, 'bench', str(runtime)],
                                    env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        write(root/'state.json', dict(status='BENCH', pid=proc.pid, gpu=gpu), exclusive=False)
        if proc.wait():
            raise RuntimeError('B1 measurement failed; preserve artifacts')
        write(root/'state.json', dict(status='BENCHMARKED', gpu=gpu), exclusive=False)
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
    external = ([runs/TRAIN[dataset], runs/FORMAL[dataset], runs/LORA_ACTION, runs/LORA_GAIN,
                 releases/f'{LORA_GAIN}-release'] if dataset == 'lora' else
                [runs/TRAIN[dataset], runs/FORMAL[dataset], runs/R69_RUN, runs/WISIG_PARENT, releases/R69_RELEASE,
                 releases/'20261125-phase1-wisig-native-fir-source-m4-r01-release'])
    rt.update(dataset=dataset, run_id=run, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases/f'{run}-release'), run_root=str(runs/run),
              external_releases=[str(path) for path in external])
    release(repo, output, rt, ssh_config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for action in ('dispatch', 'bench'):
        commands.add_parser(action).add_argument('runtime', type=Path)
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
        bench(read(args['runtime']))
