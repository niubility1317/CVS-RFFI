"""Measure the fixed distilled recovery and default-head B1 path on source packets."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_distilled_formal as formal
from experiments.pamf_lora_main import shared_distilled_train as candidate
from experiments.pamf_lora_main import shared_scratch_relaxed_latency as base
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus

RUN = '20261129-phase1-shared-distill-relaxed-latency-s2026112979-r01'


@contextmanager
def scope():
    old = (base.formal, base.candidate)
    try:
        base.formal, base.candidate = formal, candidate
        yield
    finally:
        base.formal, base.candidate = old


def dispatch(runtime):
    rt = read(runtime)
    root, project = Path(rt['run_root']), Path(rt['project'])
    root.mkdir(exist_ok=False)
    try:
        while True:
            main = read(project/'runs'/candidate.RUN/'state.json')
            retry = read(project/'runs'/formal.WISIG_RUN/'state.json')
            lora = formal.checkpoint_folder(project, 'lora')/'fit.json'
            if retry['status'] == 'FAILED' or (main['status'] == 'FAILED' and not lora.is_file()):
                raise RuntimeError('A source training row failed without a frozen checkpoint')
            if lora.is_file() and retry['status'] == 'SOURCE_FROZEN':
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
    rt = {key: source[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    rt.update(run_id=RUN, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(project/'releases'/f'{RUN}-release'), run_root=str(project/'runs'/RUN),
              allowed_gpus=[0, 5], external_releases=[str(project/'runs'/candidate.RUN), str(project/'runs'/formal.WISIG_RUN)])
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
    with scope():
        {'dispatch': dispatch, 'worker': base.worker, 'publish': publish}[action](**args)
