"""Use the independent truth-last scorer for the fixed scratch candidate."""

import argparse
import os
from pathlib import Path

from experiments.pamf_lora_main import shared_jointfailure_formal_score as scoring
from experiments.pamf_lora_main import shared_scratch_train as source_run


def score(action, **kwargs):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Independent truth-side scoring must be CPU-only')
    old = scoring.formal.PARENT
    try:
        scoring.formal.PARENT = source_run.RUN
        return (scoring.score_lora if action == 'lora' else scoring.score_wisig)(**kwargs)
    finally:
        scoring.formal.PARENT = old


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
    score(action, **args)
