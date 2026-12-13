"""Use the WiSig truth-last comparison pipeline and immutable control predictions."""
import argparse
from functools import partial
from pathlib import Path

from experiments.cric_dura_comparison.io import read
from experiments.pamf_wisig_branch_style import runner as matched
from experiments.pamf_wisig_branch_style.summary import analyze

from .plan import ARMS, OWNER, RUN, FAST_RUN, row_id, source_config

MODULE = 'experiments.pamf_wisig_w24.runner'


def dispatch(runtime):
    if runtime['run_id'] not in (RUN, FAST_RUN):
        raise ValueError('Expected the registered W24 release')
    matched.WORKER_MEMORY_MIB = 7200
    return matched.dispatch(
        runtime, preparer=partial(matched.prepare, arms=ARMS, run_id=runtime['run_id'], make_row=row_id,
                                  make_source=source_config),
        launcher=partial(matched.launch, worker_module=MODULE),
        analyzer=partial(analyze, arms=ARMS, baseline_arm='packet'), shared_memory=True, max_per_gpu=1,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['dispatch', 'worker', 'publish'])
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--packed', action='store_true')
    parser.add_argument('--kind', choices=['smoke', 'train', 'predict', 'score'])
    args = parser.parse_args()
    if args.action == 'publish':
        from experiments.pamf_wisig_branch_style.publish import publish
        publish(Path.cwd(), args.output, args.config, run_id=FAST_RUN if args.packed else RUN,
                module=MODULE, owner=OWNER)
    elif args.action == 'dispatch':
        dispatch(read(args.config))
    else:
        matched.worker(read(args.config), args.kind, source_module=__package__ + '.source')
