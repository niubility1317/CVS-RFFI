"""Source-only pairwise reliability training for common physical/real-gain fusion."""
import argparse
from pathlib import Path, PurePosixPath

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import shared_calibrated_run as base
from experiments.pamf_lora_main.shared_dura_realgain_run import REFERENCE, dispatch

RUN = '20261129-phase1-shared-spectrumrank-gain-s2026112957-r01'
PARENT, SEED, STEPS = base.PARENT, base.SEED, base.STEPS
TARGET_REQUIRED_FILES = base.TARGET_REQUIRED_FILES


def bind_target(rt, dataset):
    old = base.RUN
    try:
        base.RUN = RUN
        return base.bind_target(rt, dataset)
    finally:
        base.RUN = old


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit
    source = read(context)
    rt = {k: source[k] for k in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    rt.update(run_id=RUN, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases/f'{RUN}-release'), run_root=str(runs/RUN),
              lora_frozen_root=str(runs/PARENT), allowed_gpus=[0, 7],
              external_releases=[str(runs/n) for n in (base.LORA_ACTION, base.LORA_GAIN, base.WISIG_CACHE,
                  base.WISIG_PACKET, base.WISIG_PARENT, PARENT,
                  '20261128-diagnostic-lora-r69-full-w24-s2026112895-r01')]+[str(releases/REFERENCE)])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for action in ('dispatch', 'worker'):
        child = commands.add_parser(action)
        child.add_argument('runtime', type=Path)
        if action == 'worker':
            child.add_argument('dataset', choices=('lora', 'wisig'))
    pub = commands.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+field, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    if action == 'dispatch':
        dispatch(args['runtime'], worker_module=__spec__.name, success_status='SOURCE_FROZEN')
    elif action == 'worker':
        base.fit(read(args['runtime']), args['dataset'], pairwise=True, physical=True, spectral=True)
    else:
        publish(**args)
