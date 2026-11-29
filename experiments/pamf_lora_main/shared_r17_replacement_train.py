"""Retrain affected WiSig rows with the pre-target source-selected R17 teacher."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_distilled_train as initial
from experiments.pamf_lora_main import shared_scratch_train as base
from experiments.pamf_lora_main.dura_real_gain_fit import WISIG_PARENT, wisig_models
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus
from experiments.pamf_lora_main.shared_innovation_model import SharedInnovationDura
from experiments.pamf_lora_main.shared_scratch_relaxed_model import ScratchRelaxedDuraRealGain

SEED = 2026112979
VARIANTS = {
    'extended': ('20261130-phase1-shared-extended-wisig-r17-s2026112979-r02', 36000, ScratchRelaxedDuraRealGain, 0),
    'innovation': ('20261130-phase1-shared-innovation-wisig-r17-s2026112979-r02', 10000, SharedInnovationDura, 6),
}


def r17_teacher(rt, dataset):
    if dataset != 'wisig':
        raise ValueError('Replacement teacher is WiSig only')
    _, _, expert = wisig_models(Path(rt['project']), rt['frozen_sources'])
    return lambda received: expert(received)[0]


@contextmanager
def training_settings(variant):
    run, steps, model, _ = VARIANTS[variant]
    old = (initial.RUN, initial.SEED, initial.STEPS, initial.ScratchRelaxedDuraRealGain,
           initial.load_expert, initial.restoration_teacher_name, base.BATCH)
    try:
        initial.RUN, initial.SEED, initial.STEPS, initial.ScratchRelaxedDuraRealGain = run, SEED, steps, model
        initial.load_expert = r17_teacher
        initial.restoration_teacher_name = lambda dataset: 'WiSig source-selected R17' if dataset == 'wisig' else None
        base.BATCH = {'lora': 2, 'wisig': 16}
        yield
    finally:
        (initial.RUN, initial.SEED, initial.STEPS, initial.ScratchRelaxedDuraRealGain,
         initial.load_expert, initial.restoration_teacher_name, base.BATCH) = old


def dispatch(runtime):
    rt = read(runtime)
    root = Path(rt['run_root'])
    run, _, _, gpu = VARIANTS[rt['variant']]
    if rt['run_id'] != run:
        raise ValueError('Wrong replacement run')
    root.mkdir(exist_ok=False)
    (root/'wisig').mkdir()
    try:
        while gpu not in free_gpus():
            write(root/'state.json', dict(status='WAIT_REGISTERED_GPU', truth_read=False), exclusive=False)
            time.sleep(30)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2',
                   OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
        with (root/'wisig-worker.log').open('x', encoding='utf-8') as log:
            job = subprocess.Popen([sys.executable, '-u', '-m', __spec__.name, 'worker', str(runtime)],
                                   env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            write(root/'state.json', dict(status='RUNNING', worker=job.pid, gpu=gpu, truth_read=False), exclusive=False)
            code = job.wait()
        write(root/'state.json', dict(status='SOURCE_FROZEN' if code == 0 else 'FAILED', exit_code=code,
                                     truth_read=False), exclusive=False)
        if code:
            raise RuntimeError(f'WiSig replacement worker failed: {code}')
    except Exception as error:
        write(root/'state.json', dict(status='FAILED', error=str(error), truth_read=False), exclusive=False)
        raise


def worker(runtime):
    rt = read(runtime)
    with training_settings(rt['variant']):
        initial.worker(runtime, 'wisig')


def publish(repo, output, context, ssh_config, variant):
    from experiments.pamf_lora_main.publish import release, release_commit
    source = read(context)
    rt = {key: source[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    run, _, _, gpu = VARIANTS[variant]
    rt.update(run_id=run, variant=variant, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases/f'{run}-release'), run_root=str(runs/run), allowed_gpus=[gpu],
              external_releases=[str(runs/base.WISIG_CACHE), str(runs/WISIG_PARENT), str(releases/base.REFERENCE)])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for phase in ('dispatch', 'worker'):
        actions.add_parser(phase).add_argument('runtime', type=Path)
    pub = actions.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+field, type=Path, required=True)
    pub.add_argument('--variant', choices=tuple(VARIANTS), required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    {'dispatch': dispatch, 'worker': worker, 'publish': publish}[action](**args)
