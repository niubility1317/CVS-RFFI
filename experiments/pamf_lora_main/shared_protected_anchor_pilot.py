"""Two-view screen for the independently trained protected-anchor restorer."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import shared_protected_anchor_train as source
from experiments.pamf_lora_main import shared_trajectory_pilot_predict as prediction
from experiments.pamf_lora_main import shared_trajectory_pilot_score as scoring

RUN = '20261130-phase1-shared-protected-anchor-pilot-s2026112979-r01'
MODULE = 'experiments.pamf_lora_main.shared_protected_anchor_pilot'
EXIT_MODES = ('anchor', 'map1', 'map2', 'map3', 'final')


def final_screen(result, dataset):
    clean = result['views']['clean']['pairs']['final']
    hard = result['views']['practical_low_urban']['pairs']['final']
    margin = scoring.HALF_MARGIN[dataset]
    controls = {}
    for name in result['modes'][:4]:
        net = clean[name]['net']
        halves = hard[name]['half_nets']
        controls[name] = {'clean_net': net, 'low_urban_half_nets': halves,
                          'pass': net >= -2 and min(halves) >= margin}
    return dict(controls=controls, passed=all(check['pass'] for check in controls.values()),
                half_margin_packets=margin, max_clean_loss_packets=2)


@contextmanager
def pilot_scope():
    settings = dict(RUN=RUN, MODULE=MODULE, EXIT_MODES=EXIT_MODES,
                    CANDIDATE_RUNS={dataset: source.RUN for dataset in prediction.ROWS},
                    CANDIDATE_SEED=source.SEED, load_candidate=source.load_frozen)
    previous = {name: getattr(prediction, name) for name in settings}
    summarize = scoring.summarize

    def protected_summary(dataset, *args):
        result = summarize(dataset, *args)
        result['final_screen'] = final_screen(result, dataset)
        return result

    try:
        for name, value in settings.items():
            setattr(prediction, name, value)
        scoring.summarize = protected_summary
        yield
    finally:
        scoring.summarize = summarize
        for name, value in previous.items():
            setattr(prediction, name, value)


def dispatch(runtime):
    rt = read(runtime)
    if rt['run_id'] != RUN:
        raise ValueError('Expected the protected-anchor pilot run')
    state_path = Path(rt['project'])/'runs'/source.RUN/'state.json'
    print('WAIT_PROTECTED_ANCHOR_SOURCE_FROZEN', flush=True)
    deadline = time.monotonic() + 12*3600
    while time.monotonic() < deadline:
        try:
            state = read(state_path)
        except (FileNotFoundError, json.JSONDecodeError):
            state = {}
        if state.get('status') == 'FAILED':
            raise RuntimeError('Protected-anchor source training failed')
        if state.get('status') == 'SOURCE_FROZEN':
            return prediction.dispatch(runtime)
        time.sleep(30)
    raise TimeoutError('Protected-anchor source freezing did not complete')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('dispatch').add_argument('runtime', type=Path)
    worker = actions.add_parser('worker')
    worker.add_argument('runtime', type=Path)
    worker.add_argument('dataset', choices=tuple(prediction.ROWS))
    for action, data_args in (('score-lora', ('dataset', 'controls-root')), ('score-wisig', ('project',))):
        command = actions.add_parser(action)
        for field in ('root', *data_args, 'output'):
            command.add_argument('--'+field, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    if action.startswith('score'):
        if os.environ.get('CUDA_VISIBLE_DEVICES') not in ('', '-1') or args['output'].exists():
            parser.error('Independent CPU scoring and an unused output root are required')
    with pilot_scope():
        {'dispatch': dispatch, 'worker': prediction.worker,
         'score-lora': scoring.score_lora, 'score-wisig': scoring.score_wisig}[action](**args)


if __name__ == '__main__':
    main()
