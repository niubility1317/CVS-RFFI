"""Retrain the packet-relaxed common model from scratch on each source U."""

import argparse
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import shared_scratch_train as base
from experiments.pamf_lora_main.shared_scratch_relaxed_model import ScratchRelaxedDuraRealGain

RUN = '20261129-phase1-shared-scratch-relaxed-s2026112967-r01'
SEED, STEPS = 2026112967, 10000


@contextmanager
def scope():
    names = ('RUN', 'SEED', 'STEPS', 'ScratchDuraRealGain')
    old = {name: getattr(base, name) for name in names}
    try:
        for name, value in zip(names, (RUN, SEED, STEPS, ScratchRelaxedDuraRealGain), strict=True):
            setattr(base, name, value)
        yield
    finally:
        for name, value in old.items():
            setattr(base, name, value)


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit
    source = read(context)
    rt = {k: source[k] for k in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    rt.update(run_id=RUN, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases/f'{RUN}-release'), run_root=str(runs/RUN), allowed_gpus=[0, 5],
              external_releases=[str(runs/base.LORA_GAIN), str(runs/base.WISIG_CACHE), str(releases/base.REFERENCE)])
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
        if action == 'dispatch':
            base.dispatch(args['runtime'], worker_module=__spec__.name, success_status='SOURCE_FROZEN')
        elif action == 'worker':
            base.worker(**args)
        else:
            publish(**args)
