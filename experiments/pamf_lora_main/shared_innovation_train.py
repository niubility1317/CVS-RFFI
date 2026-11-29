"""Source-U teacher training for the shared real-innovation DURA candidate."""
import argparse
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import shared_distilled_train as initial
from experiments.pamf_lora_main import shared_scratch_train as base
from experiments.pamf_lora_main.dura_real_gain_fit import LORA_ACTION
from experiments.pamf_lora_main.shared_innovation_model import SharedInnovationDura

RUN = '20261130-phase1-shared-innovation-s2026112979-r01'
SEED, STEPS = 2026112979, 10000
BATCH = {'lora': 2, 'wisig': 16}


@contextmanager
def training_settings():
    old = initial.RUN, initial.SEED, initial.STEPS, initial.ScratchRelaxedDuraRealGain, base.BATCH
    try:
        initial.RUN, initial.SEED, initial.STEPS = RUN, SEED, STEPS
        initial.ScratchRelaxedDuraRealGain, base.BATCH = SharedInnovationDura, BATCH
        yield
    finally:
        initial.RUN, initial.SEED, initial.STEPS, initial.ScratchRelaxedDuraRealGain, base.BATCH = old


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit
    source = read(context)
    rt = {key: source[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    rt.update(run_id=RUN, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases/f'{RUN}-release'), run_root=str(runs/RUN), allowed_gpus=[2, 6],
              external_releases=[str(runs/base.LORA_GAIN), str(runs/LORA_ACTION), str(runs/base.WISIG_CACHE),
                                 str(releases/base.REFERENCE), str(runs/initial.R69_RUN), str(releases/initial.R69_RELEASE)])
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
    with training_settings():
        if action == 'dispatch':
            base.dispatch(args['runtime'], worker_module=__spec__.name, success_status='SOURCE_FROZEN')
        elif action == 'worker':
            initial.worker(**args)
        else:
            publish(**args)
