"""Evaluate fixed native Practical checkpoint combinations with no new training."""

import argparse
import copy
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.pamf_lora_main import unified_group_tuning_source as previous
from experiments.pamf_lora_main import unified_stage_tuning_source as stage
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_practical_stage_tuning import PracticalStageTunedRecovery
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261202-phase1-unified-practical-parameter-merge-source-s2026122071-r01'
MODULE = 'experiments.pamf_lora_main.unified_parameter_merge_source'
STATUS = 'SOURCE_PRACTICAL_PARAMETER_MERGE'
PANEL_COMMIT = '876056dee94d1432da1725a59d29b434d3e2c103'
SOURCES = (('group_projected', previous.RUN, previous.GROUP_COMMIT, previous.STATUS),
           ('low_panel_projected', previous.GUARD_RUN, PANEL_COMMIT, previous.GUARD_STATUS))
STRENGTHS = {'half_strength_merge': .5, 'full_strength_merge': 1.}
MODES = (*previous.GUARD_MODES, *STRENGTHS)
GPUS, VIEWS, COUNT = stage.GPUS, stage.VIEWS, stage.COUNT
read, write, matched, route = stage.read, stage.write, stage.matched, stage.route


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project/'runs'/RUN:
        raise ValueError('Expected an immutable Practical parameter-merge run')
    return rt, project, root


def load_update(project, source, side):
    _, run, commit, status = source
    folder = project/'runs'/run/side
    proof = read(folder/'fit.json')
    expected = dict(status=f'{status}_WEIGHTS_FROZEN', dataset=side, code_commit=commit,
                    source_role='U_s', fit_cases=list(VIEWS[1:]), fit_packets=stage.cache.FIT_COUNT,
                    low_urban_views=stage.cache.FIT_COUNT, steps=stage.STEPS, seed=stage.SEED,
                    matched_arms=['projected'], reference=route.CONTROLS[side],
                    source_tx_reads=0, source_v_reads=0, target_reads=0)
    if any(proof.get(key) != value for key, value in expected.items()):
        raise ValueError('Expected a source-qualified matched stage checkpoint')
    payload = torch.load(folder/'heads.pt', map_location='cpu', weights_only=True)
    if payload['proof'] != proof or set(payload['weights']) != {'projected'}:
        raise ValueError('Wrong frozen Practical stage payload')
    return payload['weights']['projected']


def merge(base, first, second, strength):
    if not 0. <= strength <= 1. or base.keys() != first.keys() or base.keys() != second.keys():
        raise ValueError('Convex Practical merge requires matched trainable-stage states')
    result = {}
    for name, origin in base.items():
        a, b = first[name], second[name]
        if any(x.shape != origin.shape or x.dtype != origin.dtype for x in (a,b)) or not origin.is_floating_point():
            raise ValueError(f'Unexpected selected stage tensor {name}')
        if not all(bool(x.isfinite().all()) for x in (origin,a,b)):
            raise FloatingPointError(f'Nonfinite selected stage tensor {name}')
        result[name] = torch.lerp(origin, torch.lerp(a, b, .5), strength)
    return result


def build(rt, project, side, source_ids, fixed, anchor, teacher):
    device = next(fixed.parameters()).device
    updates = [load_update(project, source, side) for source in SOURCES]
    base_stages = PracticalStageTunedRecovery(fixed, anchor).trainable_stages()
    base = {name:p.detach().cpu() for name,p in base_stages.state_dict().items()}
    fixed.requires_grad_(False)
    models, weights = {}, {}
    for mode,strength in STRENGTHS.items():
        merged = merge(base, *updates, strength)
        model = PracticalStageTunedRecovery(copy.deepcopy(fixed), anchor)
        model.trainable_stages().load_state_dict(merged, strict=True)
        models[mode] = model.eval().requires_grad_(False)
        weights[mode] = merged

    fit_ids, _ = stage.cache.previous.fit_and_used(np.asarray(source_ids))
    clean, received, clean_logits, received_logits = stage.cache.load_fit(rt, side, fit_ids, device)
    batch = stage.FIT_BATCH[side]
    raw = received[:batch]
    native = raw if side == 'lora' else pair(raw)
    with torch.no_grad():
        logits = teacher(torch.cat((clean[:batch], raw)))
        torch.testing.assert_close(logits, torch.cat((clean_logits[:batch],received_logits[:batch])), rtol=1.e-5, atol=1.e-5)
        for model in models.values():
            # The candidate's deployed full two-branch graph and selected form must agree.
            native_out = model(native)
            selected, valid = model.selected(raw)
            if not bool(valid) or native_out.shape != native.shape or native_out.dtype != native.dtype:
                raise ValueError('Practical merge changed its native IQ contract')
            torch.testing.assert_close(native_out if side == 'lora' else complex_iq(native_out), selected, rtol=0, atol=0)
    print('PRACTICAL_PARAMETER_MERGE_NATIVE_SMOKE', side, 'PASS', flush=True)
    proof = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=rt['code_commit'], steps=0,
                 source_role='U_s', source_tx_reads=0, source_v_reads=0, target_reads=0,
                 ancestors={purpose:run for purpose,run,_,_ in SOURCES}, merge_strengths=STRENGTHS,
                 mix=.5, parameters=sum(t.numel() for t in base.values()), reference=route.CONTROLS[side])
    folder = Path(rt['run_root'])/side
    with (folder/'heads.pt').open('xb') as stream:
        torch.save(dict(proof=proof, weights=weights), stream)
    write(folder/'fit.json', proof)
    return models


def worker(runtime, side):
    rt, project, _ = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected physical GPU for Practical parameter merge')
    numerical_policy()
    _, ids, _ = route.joint.window_screen.source_with_spawn_path(rt, side)
    teacher = route.joint.source_teacher(rt, side)
    fixed = route.load_model(project, side, torch.device('cuda'))
    anchor = matched.stage.load_anchor(project, side)
    models = build(rt, project, side, ids, fixed, anchor, teacher)
    stage.predict_v(rt, project, side, fixed, anchor, models, teacher, modes=MODES, cached_modes=previous.GUARD_MODES,
                    parent_run=previous.GUARD_RUN, parent_commit=PANEL_COMMIT, parent_frozen=previous.frozen)


def frozen(root, side, code):
    proof = read(root/side/'fit.json')
    expected = dict(status=f'{STATUS}_WEIGHTS_FROZEN', code_commit=code, source_tx_reads=0,
                    ancestors={purpose:run for purpose,run,_,_ in SOURCES}, mix=.5, merge_strengths=STRENGTHS)
    if any(proof.get(key) != value for key, value in expected.items()):
        raise ValueError('Missing frozen Practical merge ancestry')
    return matched.frozen(root, side, code, modes=MODES, steps=0, cases=VIEWS, count=COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root/'state.json')['status'] != f'{STATUS}_FROZEN':
        raise ValueError('Practical truth requires both frozen matrices and independent CPU scoring')
    complete = {side:frozen(root, side, rt['code_commit']) for side in GPUS}
    for side, (ids, rx, days, prediction, errors) in complete.items():
        truth = matched.validation.source_truth(project, side, ids, rx)
        comparisons = {}
        controls = ('full','group_projected','low_panel_projected')
        for candidate in STRENGTHS:
            modes = (*controls,candidate)
            indices = [MODES.index(name) for name in modes]
            comparisons[candidate] = summarize(prediction[:, indices], truth, rx, days, modes, draws=2000, seed=matched.SEED)
        cases = matched.report_cases(prediction, truth, errors, modes=MODES, cases=VIEWS)
        write(root/side/'source-scores.json', dict(status=f'{STATUS}_SCORED', dataset=side, truth_last=True,
              target_reads=0, comparisons=comparisons, cases=cases))


def dispatch(runtime):
    rt, _, root = spec(runtime)
    route.joint.window_screen.run_workers(runtime, run=RUN, module=MODULE, gpus=GPUS)
    atomic = route.joint.training.write_atomic
    try:
        for side in GPUS:
            frozen(root, side, rt['code_commit'])
        atomic(root/'state.json', dict(status=f'{STATUS}_FROZEN', target_reads=0))
        with (root/'score.log').open('x', encoding='utf-8') as log:
            subprocess.run([sys.executable, '-u', '-m', MODULE, 'score', str(runtime)], check=True,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT)
        for side in GPUS:
            result = read(root/side/'source-scores.json')
            if result['status'] != f'{STATUS}_SCORED' or not result['truth_last']:
                raise ValueError('Incomplete Practical parameter-merge score')
    except (OSError, ValueError, subprocess.SubprocessError):
        atomic(root/'state.json', dict(status=f'{STATUS}_SCORING_FAILED', target_reads=0))
        raise
    atomic(root/'state.json', dict(status=f'{STATUS}_SCORED', truth_last=True, target_reads=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker', 'score'):
        action = actions.add_parser(name)
        action.add_argument('runtime', type=Path)
        if name == 'worker':
            action.add_argument('side', choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch':dispatch,'worker':worker,'score':score}[args.pop('action')](**args)
