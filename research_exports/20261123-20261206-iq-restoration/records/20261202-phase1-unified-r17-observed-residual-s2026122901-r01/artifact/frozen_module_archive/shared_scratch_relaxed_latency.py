"""Measure source-only B1 latency of the frozen scratch-relaxed path."""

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
from experiments.pamf_lora_main.dura_real_gain_fit import as_complex
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus
from experiments.pamf_lora_main.shared_jointfailure_latency import component_parameters
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher
from experiments.pamf_lora_main import shared_scratch_relaxed_formal as formal
from experiments.pamf_lora_main import shared_scratch_relaxed_train as candidate

RUN = '20261129-phase1-shared-scratch-relaxed-latency-s2026112967-r01'


@torch.no_grad()
def worker(runtime, dataset):
    rt = read(runtime)
    with formal.scope():
        source, ids = formal.base.source_run.source_data(rt, dataset)
        model = formal.base.load_candidate(Path(rt['project']), dataset)
        teacher = source_teacher(rt, dataset)
        reader = inspect.getclosurevars(teacher).nonlocals['reader']
        raw = source[np.asarray(ids[:2])]

        def decide(batch):
            signal = as_complex(batch)
            return np.asarray(teacher(model(signal)).argmax(1).cpu().tolist(), dtype=np.int16)

        expected = decide(raw)
        actual = np.concatenate([decide(raw[i:i+1]) for i in range(2)])
        if expected.shape != (2,) or not np.array_equal(expected, actual):
            raise ValueError('B1 source predictions disagree with formal batch path')
        print('SCRATCH_RELAXED_LATENCY_SOURCE_SMOKE', dataset, 'PASS', flush=True)
        for _ in range(10):
            decide(raw[:1])
        torch.cuda.synchronize()
        timings = []
        for _ in range(100):
            start = time.perf_counter()
            decide(raw[:1])
            torch.cuda.synchronize()
            timings.append(1000*(time.perf_counter()-start))
        values = dict(dataset=dataset, candidate=candidate.RUN, batch=1, samples=100, warmup=10,
                      gpu=torch.cuda.get_device_name(), recovery=component_parameters((model,)),
                      classifier=component_parameters((reader,)), ms_mean=float(np.mean(timings)),
                      ms_median=float(np.median(timings)), ms_p95=float(np.percentile(timings, 95)),
                      source_only=True, truth_read=False, scope='CPU input to synchronized default-head prediction',
                      checkpoint_load_included=False, signal_generation_included=False)
        write(Path(rt['run_root'])/(dataset+'.json'), values)
        print('SCRATCH_RELAXED_LATENCY_COMPLETE', dataset, values, flush=True)


def dispatch(runtime):
    rt = read(runtime)
    root, project = Path(rt['run_root']), Path(rt['project'])
    root.mkdir(exist_ok=False)
    try:
        while True:
            state = read(project/'runs'/candidate.RUN/'state.json')
            if state['status'] == 'FAILED':
                raise RuntimeError('Scratch-relaxed source training failed')
            if state['status'] == 'SOURCE_FROZEN':
                break
            write(root/'state.json', dict(status='WAIT_SOURCE_FROZEN', truth_read=False), exclusive=False)
            time.sleep(30)
        while True:
            available = [gpu for gpu in free_gpus() if gpu in rt['allowed_gpus']]
            if available:
                break
            write(root/'state.json', dict(status='WAIT_REGISTERED_GPU', truth_read=False), exclusive=False)
            time.sleep(30)
        gpu = available[0]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2',
                   OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
        for dataset in ('lora', 'wisig'):
            with (root/(dataset+'.log')).open('x', encoding='utf-8') as out:
                job = subprocess.Popen([sys.executable, '-u', '-m', __spec__.name, 'worker', str(runtime), dataset],
                                       env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
                write(root/'state.json', dict(status='MEASURING', dataset=dataset, worker=job.pid, gpu=gpu,
                                             truth_read=False), exclusive=False)
                if job.wait():
                    raise RuntimeError(f'{dataset} source-only latency worker failed')
        write(root/'state.json', dict(status='COMPLETE', gpu=gpu, truth_read=False), exclusive=False)
    except Exception as error:
        write(root/'state.json', dict(status='FAILED', error=str(error), truth_read=False), exclusive=False)
        raise


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit
    source = read(context)
    rt = {k: source[k] for k in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    rt.update(run_id=RUN, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(project/'releases'/f'{RUN}-release'), run_root=str(project/'runs'/RUN),
              allowed_gpus=[0, 5], external_releases=[str(project/'runs'/candidate.RUN)])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for phase in ('dispatch', 'worker'):
        child = actions.add_parser(phase)
        child.add_argument('runtime', type=Path)
        if phase == 'worker':
            child.add_argument('dataset', choices=('lora', 'wisig'))
    pub = actions.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+field, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    {'dispatch': dispatch, 'worker': worker, 'publish': publish}[action](**args)
