"""Source-only B1 latency after both extended source weights freeze."""
import argparse
from contextlib import contextmanager
from pathlib import Path

from experiments.pamf_lora_main import shared_distilled_latency as previous
from experiments.pamf_lora_main import shared_extended_formal as formal
from experiments.pamf_lora_main import shared_extended_train as candidate

RUN = '20261130-phase1-shared-extended-latency-s2026112979-r01'


@contextmanager
def scope():
    old = previous.RUN, previous.candidate, previous.__spec__
    try:
        previous.RUN, previous.candidate, previous.__spec__ = RUN, candidate, __spec__
        with formal.scope(), previous.scope():
            yield
    finally:
        previous.RUN, previous.candidate, previous.__spec__ = old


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
