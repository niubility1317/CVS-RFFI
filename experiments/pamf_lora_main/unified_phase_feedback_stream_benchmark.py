"""Compare staged and streaming LoRa inference with the same frozen source inputs."""

import argparse
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_scratch_formal as prediction
from experiments.pamf_lora_main import unified_phase_feedback_group as group
from experiments.pamf_lora_main import unified_phase_feedback_train as training
from experiments.pamf_lora_main.dura_real_gain_fit import as_complex
from experiments.pamf_lora_main.shared_jointfailure_formal_retry import threaded_views
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher


RUN = f'20261130-phase1-unified-lora-stream-s{training.SEED}-r01'
MODULE = 'experiments.pamf_lora_main.unified_phase_feedback_stream_benchmark'
GPU, COUNT, WORKERS = 0, 192, 4
VIEW = 'practical_low_urban'
RECEIVER = 'synthetic-source-u'


@torch.no_grad()
def worker(runtime):
    rt = read(runtime)
    project = Path(rt['project'])
    parent = read(project / 'releases' / (group.RUN + '-release') / 'runtime.json')
    if (parent['code_commit'] != rt['training_code_commit']
            or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPU)):
        raise ValueError('Expected the registered frozen training release and benchmark GPU')
    source, ids = training.source.source_data(rt, 'lora')
    raw = np.ascontiguousarray(source[np.asarray(ids[:COUNT])])
    if as_complex(raw[:prediction.LORA_BATCH]).shape != (prediction.LORA_BATCH, 8192) or len(raw) != COUNT:
        raise ValueError('Expected 192 native LoRa source-U packets in the registered order')
    restorer = training.load_frozen_model(project, 'lora', 'feedback', rt['training_code_commit'])
    reader = source_teacher(rt, 'lora')
    from experiments.pamf_lora_main.w24_native_full import native_full_view

    def channel(view, receiver, item):
        index, packet = item
        return native_full_view(packet, view, receiver, index, RUN)

    def decide(batch):
        return reader(restorer(as_complex(batch))).argmax(1).cpu().numpy().astype(np.int16, copy=False)

    def staged(packets):
        obs = threaded_views(channel, VIEW, RECEIVER, packets, WORKERS)
        size = prediction.LORA_BATCH
        return np.concatenate([decide(obs[start:start + size]) for start in range(0, len(obs), size)])

    def streamed(packets):
        return prediction.predict_lora_view(packets, view=VIEW, receiver=RECEIVER, channel=channel,
                                            workers=WORKERS, decide=decide)

    smoke = raw[:prediction.LORA_BATCH]
    if not np.array_equal(staged(smoke), streamed(smoke)):
        raise ValueError('Frozen source checkpoint smoke differs on the streamed path')
    print('LORA_STREAM_SOURCE_SMOKE PASS', flush=True)

    durations = {'staged': [], 'streamed': []}
    reference = None
    for operation in (staged, streamed, streamed, staged):
        torch.cuda.synchronize()
        started = perf_counter()
        decisions = operation(raw)
        torch.cuda.synchronize()
        durations[operation.__name__].append(perf_counter() - started)
        if decisions.shape != (COUNT,) or (reference is not None and not np.array_equal(decisions, reference)):
            raise ValueError('Matched source packet decisions differ between timed predictions')
        reference = decisions

    staged_s, streamed_s = (float(np.median(durations[key])) for key in durations)
    write(Path(rt['run_root']) / 'result.json', dict(
        status='COMPLETE', source_only=True, target_reads=0, truth_read=False, candidate='feedback',
        source_packets=COUNT, decisions_equal=COUNT, view=VIEW, batch=prediction.LORA_BATCH, cpu_workers=WORKERS,
        gpu=GPU, training_code_commit=rt['training_code_commit'], benchmark_code_commit=rt['code_commit'],
        staged_seconds=durations['staged'], streamed_seconds=durations['streamed'],
        median_speedup=staged_s / streamed_s, wall_time_reduction=1 - streamed_s / staged_s,
    ))
    print('LORA_STREAM_SOURCE_BENCHMARK COMPLETE', flush=True)


def dispatch(runtime):
    rt = read(runtime)
    root, project = Path(rt['run_root']), Path(rt['project'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected the registered benchmark root')
    if GPU not in training.eligible_gpus():
        raise ValueError(f'Physical GPU {GPU} has less than the registered free memory')
    root.mkdir(exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(GPU), OMP_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
    with (root / 'lora.log').open('x', encoding='utf-8') as log:
        job = subprocess.Popen([sys.executable, '-u', '-m', MODULE, 'worker', str(runtime)],
                               env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        training.write_atomic(root / 'state.json', dict(status='RUNNING', worker=job.pid, gpu=GPU))
        code = job.wait()
    if code:
        training.write_atomic(root / 'state.json', dict(status='FAILED', exit_code=code, gpu=GPU))
        raise RuntimeError('LoRa source stream benchmark failed')
    training.write_atomic(root / 'state.json', dict(status='COMPLETE', gpu=GPU))


def publish(repo, output, context, ssh_config, frozen_group):
    from experiments.pamf_lora_main.publish import release, release_commit

    ctx, parent = read(context), read(frozen_group)
    if parent['run_id'] != group.RUN or parent['kind'] != 'comparison':
        raise ValueError('Expected the formal r02 group registration')
    rt = {key: ctx[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    rt.update(run_id=RUN, runner=MODULE, code_commit=release_commit(repo),
              training_code_commit=parent['code']['commit'],
              release_root=f'{project}/releases/{RUN}-release', run_root=f'{project}/runs/{RUN}',
              external_releases=[f'{project}/releases/{group.RUN}-release'])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker'):
        actions.add_parser(name).add_argument('runtime', type=Path)
    pub = actions.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config', 'frozen-group'):
        pub.add_argument('--' + field, required=True, type=Path)
    args = vars(parser.parse_args())
    action = args.pop('action')
    {'dispatch': dispatch, 'worker': worker, 'publish': publish}[action](**args)
