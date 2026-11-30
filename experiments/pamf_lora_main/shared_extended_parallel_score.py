"""Score the frozen r02 matrices through new r04 independent score roots."""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path, PurePosixPath

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import shared_fresh_barrier_report as report
from experiments.pamf_lora_main import shared_fresh_pair_compare as pair
from experiments.pamf_lora_main import shared_fresh_score_barrier as barrier

MODULE = 'experiments.pamf_lora_main.shared_extended_parallel_score'
fresh = barrier.fresh
PROJECT = PurePosixPath('/home/szu2070436088/2510044040/CV-SincNet')
EXTENDED_FORMAL_RUN = f'20261130-phase1-shared-extended-fresh-formal-s{fresh.SEED}-r02'
PAIR_RUN = f'20261130-phase1-shared-fresh-headtohead-s{fresh.SEED}-r02'


def score_run(variant):
    if variant not in fresh.MODELS:
        raise ValueError('Unknown preregistered candidate')
    return f'20261130-phase1-shared-{variant}-fresh-scorebarrier-s{fresh.SEED}-r04'


@contextmanager
def parallel_route():
    original = fresh.run_id, barrier.score_run, barrier.MODULE

    def run_id(variant, phase):
        if (variant, phase) == ('extended', 'formal'):
            return EXTENDED_FORMAL_RUN
        return original[0](variant, phase)

    try:
        fresh.run_id, barrier.score_run, barrier.MODULE = run_id, score_run, MODULE
        yield
    finally:
        fresh.run_id, barrier.score_run, barrier.MODULE = original


def require_run(runtime, run_id):
    root = Path(runtime['project'])/'runs'/run_id
    if runtime['run_id'] != run_id or Path(runtime['run_root']) != root:
        raise ValueError('Unexpected score run identity or output root')
    return root


def require_local_score_root(variant, root):
    if root.name != 'local' or root.parent.name != score_run(variant):
        raise ValueError('Unexpected local score root for the registered r04 candidate')


def dispatch(runtime):
    rt = read(runtime)
    if rt.get('phase') == 'pair':
        pair_dispatch(runtime)
        return
    require_run(rt, score_run(rt['variant']))
    with parallel_route():
        barrier.dispatch(runtime)


def publish(repo, output, context, ssh_config, variant):
    with parallel_route():
        barrier.publish(repo, output, context, ssh_config, variant)


def watch_local(variant, ssh_config, prediction_remote, local_root, dataset, exposure_file):
    with parallel_route():
        target = PROJECT/'runs'/fresh.run_id(variant, 'formal')
        if PurePosixPath(prediction_remote) != target:
            raise ValueError('LoRa scoring must use the registered formal prediction root')
        require_local_score_root(variant, local_root)
        barrier.watch_local(variant, ssh_config, prediction_remote, local_root, dataset, exposure_file)


def watch_report(variant, ssh_config, local_score_root, output):
    require_local_score_root(variant, local_score_root)
    with parallel_route():
        report.watch_report(variant, ssh_config, local_score_root, output)


def compare(action, output, **args):
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in ('', '-1'):
        raise ValueError('Independent post-hoc truth-side analysis must be CPU-only')
    if output.exists():
        raise FileExistsError('Post-hoc output root already exists')
    if action == 'pair-lora':
        require_local_score_root('innovation', args['innovation_score_root'])
        require_local_score_root('extended', args['extended_score_root'])
    with parallel_route():
        compare_dataset = pair.compare_lora if action == 'pair-lora' else pair.compare_wisig
        compare_dataset(output=output, **args)


def pair_dispatch(runtime):
    rt = read(runtime)
    output = require_run(rt, PAIR_RUN)
    compare('pair-wisig', output, project=Path(rt['project']), exposure_file=Path(rt['exposure_file']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for action in ('dispatch', 'pair-dispatch'):
        actions.add_parser(action).add_argument('runtime', type=Path)
    for action, fields in (
            ('publish', ('repo', 'output', 'context', 'ssh-config')),
            ('watch-local', ('ssh-config', 'local-root', 'dataset', 'exposure-file')),
            ('report', ('ssh-config', 'local-score-root', 'output'))):
        child = actions.add_parser(action)
        child.add_argument('--variant', choices=tuple(fresh.MODELS), required=True)
        for field in fields:
            child.add_argument('--'+field, type=Path, required=True)
        if action == 'watch-local':
            child.add_argument('--prediction-remote', required=True)
    for action, fields in (('pair-lora', ('dataset', 'innovation-score-root', 'extended-score-root')),
                           ('pair-wisig', ('project',))):
        child = actions.add_parser(action)
        for field in (*fields, 'exposure-file', 'output'):
            child.add_argument('--'+field, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    if action in ('pair-lora', 'pair-wisig'):
        compare(action, **args)
        return
    {'dispatch': dispatch, 'publish': publish, 'watch-local': watch_local,
     'report': watch_report, 'pair-dispatch': pair_dispatch}[action](**args)


if __name__ == '__main__':
    main()
