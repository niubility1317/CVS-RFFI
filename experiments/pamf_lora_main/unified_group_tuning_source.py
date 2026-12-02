"""Practical stage tuning that gives weak source pseudo-label groups a preservation gradient."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.pamf_lora_main import unified_stage_tuning_source as original
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_practical_stage_tuning import repair_and_group_keep


RUN = '20261202-phase1-unified-practical-group-tuning-source-s2026122071-r01'
GUARD_RUN = '20261202-phase1-unified-practical-low-panel-tuning-source-s2026122071-r01'
MODULE = 'experiments.pamf_lora_main.unified_group_tuning_source'
STATUS = 'SOURCE_PRACTICAL_GROUP_TUNING'
GUARD_STATUS = 'SOURCE_PRACTICAL_LOW_PANEL_TUNING'
PARENT_COMMIT = '074e1d478a6f6c37a9af19fe5bfdc2cd4fd37730'
GROUP_COMMIT = '9575bfba5a0a492b85a504b448b14f1e371e6c1b'
MODES = (*original.MODES, 'group_projected')
GUARD_MODES = (*MODES, 'low_panel_projected')
GPUS, VIEWS, COUNT = original.GPUS, original.VIEWS, original.COUNT
read, write, matched, route = original.read, original.write, original.matched, original.route


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] not in (RUN, GUARD_RUN) or root != project/'runs'/rt['run_id']:
        raise ValueError('Expected the registered Practical group-preservation experiment')
    return rt, project, root


def worker(runtime, side):
    rt, project, _ = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected physical GPU for group-preservation tuning')
    numerical_policy()
    torch.manual_seed(original.SEED)
    source, ids, spawn = route.joint.window_screen.source_with_spawn_path(rt, side)
    teacher = route.joint.source_teacher(rt, side)
    fixed = route.load_model(project, side, torch.device('cuda'))
    anchor = matched.stage.load_anchor(project, side)
    use_guard = rt['run_id'] == GUARD_RUN
    status, modes = (GUARD_STATUS, GUARD_MODES) if use_guard else (STATUS, MODES)
    models = original.fit(rt, side, source, ids, spawn, fixed, anchor, teacher, arms=('projected',),
                          objective=repair_and_group_keep, status=status, use_guard=use_guard)
    parent, commit, loader = (RUN, GROUP_COMMIT, frozen) if use_guard else (original.RUN, PARENT_COMMIT, original.frozen)
    original.predict_v(rt, project, side, fixed, anchor, models, teacher, modes=modes, cached_modes=modes[:-1],
                       parent_run=parent, parent_commit=commit, parent_frozen=loader)


def frozen(root, side, code):
    fit = read(root/side/'fit.json')
    use_guard = root.name == GUARD_RUN
    status, modes = (GUARD_STATUS, GUARD_MODES) if use_guard else (STATUS, MODES)
    expected = dict(status=f'{status}_WEIGHTS_FROZEN', fit_cases=list(VIEWS[1:]),
                    fit_packets=original.cache.FIT_COUNT, low_urban_views=original.cache.FIT_COUNT,
                    source_tx_reads=0, seed=original.SEED, matched_arms=['projected'])
    if any(fit.get(key) != value for key, value in expected.items()):
        raise ValueError('Missing the complete Practical group-preservation fit')
    if use_guard and (fit['guard_seed'] != original.SEED+1 or len(fit['guard_pool']) != fit['guard_groups']
                      or not fit['guard_pool'] or min(fit['guard_pool']) < 1):
        raise ValueError('Missing source-only low urban panel evidence')
    return matched.frozen(root, side, code, modes=modes, steps=original.STEPS, cases=VIEWS, count=COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    status, modes = (GUARD_STATUS, GUARD_MODES) if rt['run_id'] == GUARD_RUN else (STATUS, MODES)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root/'state.json')['status'] != f'{status}_FROZEN':
        raise ValueError('Expected independent CPU truth after both complete Practical prediction matrices')
    complete = {side:frozen(root, side, rt['code_commit']) for side in GPUS}
    for side, (ids, rx, days, prediction, errors) in complete.items():
        truth = matched.validation.source_truth(project, side, ids, rx)
        metrics = summarize(prediction, truth, rx, days, modes, draws=2000, seed=matched.SEED)
        control = ('full', modes[-2])
        previous = summarize(prediction[:, [modes.index(name) for name in control]], truth, rx, days, control,
                             draws=2000, seed=matched.SEED)
        cases = matched.report_cases(prediction, truth, errors, modes=modes, cases=VIEWS)
        write(root/side/'source-scores.json', dict(status=f'{status}_SCORED', dataset=side, truth_last=True,
              target_reads=0, practical=metrics, previous_projection_vs_full=previous, cases=cases))


def dispatch(runtime):
    rt, _, root = spec(runtime)
    status = GUARD_STATUS if rt['run_id'] == GUARD_RUN else STATUS
    route.joint.window_screen.run_workers(runtime, run=rt['run_id'], module=MODULE, gpus=GPUS)
    atomic = route.joint.training.write_atomic
    try:
        for side in GPUS:
            frozen(root, side, rt['code_commit'])
        atomic(root/'state.json', dict(status=f'{status}_FROZEN', target_reads=0))
        with (root/'score.log').open('x', encoding='utf-8') as log:
            subprocess.run([sys.executable, '-u', '-m', MODULE, 'score', str(runtime)], check=True,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT)
        for side in GPUS:
            s = read(root/side/'source-scores.json')
            if s['status'] != f'{status}_SCORED' or not s['truth_last']:
                raise ValueError('Incomplete source group-preservation score')
    except (OSError, ValueError, subprocess.SubprocessError):
        atomic(root/'state.json', dict(status=f'{status}_SCORING_FAILED', target_reads=0))
        raise
    atomic(root/'state.json', dict(status=f'{status}_SCORED', truth_last=True, target_reads=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker', 'score'):
        action = actions.add_parser(name)
        action.add_argument('runtime', type=Path)
        if name == 'worker':
            action.add_argument('side', choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch':dispatch, 'worker':worker, 'score':score}[args.pop('action')](**args)
