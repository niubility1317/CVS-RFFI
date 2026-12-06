"""Formal predictions for the fixed shared real-innovation candidate."""
import argparse
from contextlib import contextmanager
from pathlib import Path

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import shared_distilled_formal as previous
from experiments.pamf_lora_main import shared_innovation_train as candidate
from experiments.pamf_lora_main.shared_innovation_model import SharedInnovationDura

RUN = '20261130-phase1-shared-innovation-formal-s2026112979-r01'
WISIG_RUN = candidate.RUN
base = previous.base


def checkpoint_folder(project, dataset):
    if dataset not in ('lora', 'wisig'):
        raise ValueError('Expected registered dataset')
    return project/'runs'/candidate.RUN/dataset


def load_candidate(project, dataset):
    proof = read(checkpoint_folder(project, dataset)/'fit.json')
    if proof.get('architecture') != SharedInnovationDura.__name__:
        raise ValueError('Expected shared real-innovation architecture')
    return previous.load_candidate(project, dataset)


@contextmanager
def scope():
    old = (previous.RUN, previous.WISIG_RUN, previous.candidate, previous.__spec__,
           previous.ScratchRelaxedDuraRealGain)
    try:
        previous.RUN, previous.WISIG_RUN, previous.candidate, previous.__spec__ = RUN, candidate.RUN, candidate, __spec__
        previous.ScratchRelaxedDuraRealGain = SharedInnovationDura
        with previous.scope():
            saved_loader = previous.base.load_candidate
            try:
                previous.base.load_candidate = load_candidate
                yield
            finally:
                previous.base.load_candidate = saved_loader
    finally:
        (previous.RUN, previous.WISIG_RUN, previous.candidate, previous.__spec__,
         previous.ScratchRelaxedDuraRealGain) = old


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
        {'dispatch': previous.dispatch, 'worker': previous.base.worker, 'publish': previous.publish}[action](**args)
