"""Independent truth-last scoring of the shared innovation candidate."""
import argparse
from pathlib import Path

from experiments.pamf_lora_main import shared_innovation_formal as formal
from experiments.pamf_lora_main import shared_scratch_formal_score as base


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name, fields in (('lora', ('root', 'dataset', 'exposure-file', 'output')),
                         ('wisig', ('root', 'project', 'exposure-file', 'output'))):
        child = actions.add_parser(name)
        for field in fields:
            child.add_argument('--'+field, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    with formal.scope():
        base.score(action, **args)
