"""Full formal matrix for the scratch packet-relaxed candidate."""

import argparse
from contextlib import contextmanager
from pathlib import Path

from experiments.pamf_lora_main import shared_scratch_formal as base
from experiments.pamf_lora_main import shared_scratch_relaxed_train as candidate
from experiments.pamf_lora_main.shared_scratch_relaxed_model import ScratchRelaxedDuraRealGain

RUN = '20261129-phase1-shared-scratch-relaxed-formal-s2026112967-r01'


@contextmanager
def scope():
    old_run, old_model, old_spec = base.RUN, base.ScratchDuraRealGain, base.__spec__
    try:
        with candidate.scope():
            base.RUN, base.ScratchDuraRealGain, base.__spec__ = RUN, ScratchRelaxedDuraRealGain, __spec__
            yield
    finally:
        base.RUN, base.ScratchDuraRealGain, base.__spec__ = old_run, old_model, old_spec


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
        {'dispatch': base.dispatch, 'worker': base.worker, 'publish': base.publish}[action](**args)
