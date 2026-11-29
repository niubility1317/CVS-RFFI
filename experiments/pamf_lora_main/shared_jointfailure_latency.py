"""Measure the fixed candidate and default-head single-packet inference path."""
import argparse
import inspect
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_jointfailure_formal as formal
from experiments.pamf_lora_main import shared_jointfailure_target as pilot
from experiments.pamf_lora_main.dura_real_gain_fit import as_complex
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus

RUN = '20261129-phase1-shared-jointfailure-latency-s2026112957-r01'


def component_parameters(functions):
    """Count unique module parameters captured by the executed closures."""
    visited, parameters, modules = set(), {}, {}

    def visit(value):
        if id(value) in visited:
            return
        visited.add(id(value))
        if isinstance(value, torch.nn.Module):
            modules[type(value).__name__] = modules.get(type(value).__name__, 0) + 1
            for param in value.parameters():
                parameters[id(param)] = param.numel()
        elif inspect.isfunction(value):
            for cell in value.__closure__ or ():
                visit(cell.cell_contents)
        elif inspect.ismethod(value):
            visit(value.__self__)
            visit(value.__func__)
        elif isinstance(value, (tuple, list)):
            for item in value:
                visit(item)
    visit(functions)
    return dict(unique_parameters=sum(parameters.values()), modules=modules)


def candidate_only(decide, dataset):
    captures = inspect.getclosurevars(decide).nonlocals
    gain, physical, fusion, teacher = (captures[k] for k in ('candidate_gain', 'trained', 'fusion', 'teacher'))

    def run(raw):
        z = as_complex(raw)
        scale = z.abs().square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        normalized = z / scale
        real = gain(z) / scale if dataset == 'lora' else gain(normalized)
        restored, action = physical(normalized)
        output = fusion(normalized, real, restored, action) * scale
        return np.asarray(teacher(output).argmax(1).detach().cpu().tolist(), dtype=np.int16)

    reader = inspect.getclosurevars(teacher).nonlocals['reader']
    return run, component_parameters((gain, physical, fusion)), component_parameters((reader,))


@torch.no_grad()
def worker(runtime, dataset):
    from experiments.cric_dura_comparison.bootstrap import numerical_policy
    numerical_policy()
    rt = read(runtime)
    with pilot.target_scope():
        source, ids, decide = formal.bind(rt, dataset)
        raw = source[np.asarray(ids[:2])]
        single, recovery, classifier = candidate_only(decide, dataset)
        expected = decide(raw)[-1]
        got = np.concatenate([single(raw[i:i+1]) for i in range(2)])
        if not np.array_equal(expected, got):
            raise ValueError('Candidate-only source prediction differs from formal path')
        for _ in range(10):
            single(raw[:1])
        torch.cuda.synchronize()
        timings = []
        for _ in range(100):
            start = time.perf_counter()
            single(raw[:1])
            torch.cuda.synchronize()
            timings.append(1000 * (time.perf_counter() - start))
        values = dict(dataset=dataset, batch=1, samples=100, warmup=10, gpu=torch.cuda.get_device_name(),
            recovery=recovery, classifier=classifier, ms_mean=float(np.mean(timings)),
            ms_median=float(np.median(timings)), ms_p95=float(np.percentile(timings, 95)),
            source_only=True, truth_read=False, scope='CPU input to synchronized default-head prediction',
            checkpoint_load_included=False, signal_generation_included=False)
        write(Path(rt['run_root'])/(dataset+'.json'), values)
        print('LATENCY_COMPLETE', dataset, values, flush=True)


def dispatch(runtime):
    rt = read(runtime)
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    try:
        available = [gpu for gpu in free_gpus() if gpu in rt['allowed_gpus']]
        if not available:
            raise RuntimeError('No registered GPU has at least 8192 MiB free')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(available[0]), OMP_NUM_THREADS='2',
                   OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
        for dataset in ('lora', 'wisig'):
            with (root/(dataset+'.log')).open('x', encoding='utf-8') as out:
                result = subprocess.run([sys.executable, '-u', '-m', __spec__.name, 'worker', str(runtime), dataset],
                    env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f'{dataset} latency worker failed: {result.returncode}')
        write(root/'state.json', dict(status='COMPLETE', gpu=available[0], truth_read=False))
    except Exception as error:
        write(root/'state.json', dict(status='FAILED', error=str(error), truth_read=False))
        raise


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit
    source = read(context)
    rt = {k: source[k] for k in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    rt.update(run_id=RUN, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(project/'releases'/f'{RUN}-release'), run_root=str(project/'runs'/RUN),
              allowed_gpus=[7], external_releases=[str(project/'runs'/pilot.PARENT)])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('dispatch').add_argument('runtime', type=Path)
    child = actions.add_parser('worker')
    child.add_argument('runtime', type=Path)
    child.add_argument('dataset', choices=('lora', 'wisig'))
    pub = actions.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+field, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    {'dispatch': dispatch, 'worker': worker, 'publish': publish}[action](**args)
