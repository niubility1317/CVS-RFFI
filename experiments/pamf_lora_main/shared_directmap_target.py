"""Truth-last development pilot for the fixed direct-MAP candidate."""
import argparse
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

import numpy as np

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import shared_directmap_run as candidate
from experiments.pamf_lora_main import shared_fullfusion_target as previous
from experiments.pamf_lora_main.shared_dura_realgain_run import REFERENCE

RUN = '20261128-phase1-shared-directmap-target-pilot-s2026112957-r01'
PARENT = candidate.RUN
LORA_START = 400
WISIG_N = 2000


def wisig_target_indices(total):
    if total != 126000:
        raise ValueError('Expected the registered cross_rx population')
    excluded = np.zeros(total, dtype=bool)
    excluded[:2000] = True
    excluded[np.linspace(0, total-1, 2000, dtype=np.int64)] = True
    excluded[previous.wisig_target_indices(total)] = True
    eligible = np.flatnonzero(~excluded)
    chosen = eligible[np.linspace(0, len(eligible)-1, WISIG_N, dtype=np.int64)]
    if len(np.unique(chosen)) != WISIG_N or excluded[chosen].any():
        raise ValueError('Disjoint fixed target indices required')
    return chosen


@contextmanager
def target_scope():
    names = ('RUN', 'PARENT', 'LORA_START', 'candidate', 'wisig_target_indices', '__spec__')
    old = {name: getattr(previous, name) for name in names}
    # Capture the unmodified earlier selection before replacing the function.
    earlier = old['wisig_target_indices']
    def selection(total):
        excluded = np.zeros(total, dtype=bool)
        if total != 126000:
            raise ValueError('Expected the registered cross_rx population')
        excluded[:2000] = True
        excluded[np.linspace(0, total-1, 2000, dtype=np.int64)] = True
        excluded[earlier(total)] = True
        eligible = np.flatnonzero(~excluded)
        return eligible[np.linspace(0, len(eligible)-1, WISIG_N, dtype=np.int64)]
    replacements = (RUN, PARENT, LORA_START, candidate, selection, __spec__)
    try:
        for name, value in zip(names, replacements, strict=True):
            setattr(previous, name, value)
        yield
    finally:
        for name, value in old.items():
            setattr(previous, name, value)


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit
    source = read(context)
    rt = {k: source[k] for k in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    rt.update(run_id=RUN, runner=__spec__.name, code_commit=release_commit(repo),
        release_root=str(releases/f'{RUN}-release'), run_root=str(runs/RUN),
        lora_frozen_root=str(runs/candidate.PARENT), allowed_gpus=[4, 6],
        external_releases=[str(runs/PARENT), str(releases/REFERENCE),
                           str(runs/'20261123-phase1-wisig-r69-paired-main-m6-r01')])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for action in ('dispatch', 'worker', 'score-wisig'):
        child = actions.add_parser(action)
        child.add_argument('runtime', type=Path)
        if action == 'worker':
            child.add_argument('dataset', choices=('lora', 'wisig'))
    local = actions.add_parser('score-lora')
    local.add_argument('root', type=Path)
    local.add_argument('dataset', type=Path)
    pub = actions.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+field, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    with target_scope():
        if action == 'dispatch':
            previous.launch(args['runtime'])
        elif action == 'worker':
            previous.worker(**args)
        elif action == 'score-wisig':
            previous.score_wisig(read(args['runtime']))
        elif action == 'score-lora':
            previous.score_lora(**args)
        else:
            publish(**args)
