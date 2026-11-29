"""One-row technical replacement for the source archive import-order failure."""
import argparse
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_distilled_train as train
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus

RUN = '20261129-phase1-shared-distill-relaxed-wisig-s2026112979-r02'


def dispatch(runtime):
    rt = read(runtime)
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    (root / 'wisig').mkdir()
    try:
        if 0 not in free_gpus():
            raise RuntimeError('Registered GPU 0 has less than 8192 MiB available')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='2',
                   OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
        with (root / 'wisig-worker.log').open('x', encoding='utf-8') as log:
            job = subprocess.Popen([sys.executable, '-u', '-m', train.__spec__.name,
                                    'worker', str(runtime), 'wisig'],
                                   env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            write(root / 'state.json', dict(status='RUNNING', worker=job.pid, gpu=0))
            code = job.wait()
        if code:
            raise RuntimeError(f'WiSig source worker failed: {code}')
        write(root / 'state.json', dict(status='SOURCE_FROZEN', failures={}), exclusive=False)
    except Exception as error:
        write(root / 'state.json', dict(status='FAILED', error=str(error)), exclusive=False)
        raise


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit
    source = read(context)
    rt = {key: source[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    rt.update(run_id=RUN, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases / f'{RUN}-release'), run_root=str(runs / RUN), allowed_gpus=[0],
              external_releases=[str(runs/train.base.WISIG_CACHE), str(releases/train.base.REFERENCE),
                                 str(runs/train.R69_RUN), str(releases/train.R69_RELEASE)])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('dispatch').add_argument('runtime', type=Path)
    pub = actions.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+field, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    {'dispatch': dispatch, 'publish': publish}[action](**args)
