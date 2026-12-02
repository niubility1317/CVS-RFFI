"""Replay frozen gain/physical directions at matched fixed native RMS doses."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch import nn

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.pamf_lora_main import unified_gain_physical_source as parent
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_gain_physical import NativeGainPhysical
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261202-phase1-unified-practical-component-dose-source-s2026122111-r01'
MODULE = 'experiments.pamf_lora_main.unified_practical_component_dose'
STATUS = 'SOURCE_PRACTICAL_COMPONENT_DOSE'
PARENT_COMMIT = '998fc1c380f64794785f483892213138bb40fed7'
GPUS = {'lora': 2, 'wisig': 6}
DOSES = {'joint_05': ('joint', .005), 'joint_20': ('joint', .02), 'joint_50': ('joint', .05),
         'gain_20': ('gain', .02), 'physical_20': ('physical', .02)}
MODES = (*parent.MODES, *DOSES)
stage, read, write, route = parent.stage, parent.read, parent.write, parent.route
validation = stage.matched.validation


def apply_dose(reference, delta, dose):
    energy = delta.abs().square().mean(-1, keepdim=True).sqrt()
    scale = rms(reference)
    return reference + delta * (dose * scale / torch.maximum(energy, 1.e-6 * scale))


class NativeFixedDose(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model.eval().requires_grad_(False)

    def readouts(self, raw):
        context, action, valid = self.model.prepare(raw)
        fitted, gain, physical = self.model.steps(context, action, coupled=True, return_components=True)
        reference = context.reference
        directions = dict(joint=gain + physical, gain=gain, physical=physical)
        waves = tuple(apply_dose(reference, directions[name], dose) for name, dose in DOSES.values())
        return reference, fitted, directions, waves, valid & torch.stack([x.isfinite().all() for x in waves]).all()

    def forward(self, received, mode):
        validate_native_iq(received)
        if mode not in DOSES:
            raise ValueError('Expected a registered fixed RMS readout')
        paired = received.ndim == 3
        _, _, _, waves, valid = self.readouts(complex_iq(received) if paired else received)
        if not bool(valid):
            raise FloatingPointError('Invalid native fixed-dose waveform')
        restored = waves[tuple(DOSES).index(mode)]
        return pair(restored) if paired else restored


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected the immutable fixed-dose source run')
    return rt, project, root


def load_source_model(project, side):
    folder = project / 'runs' / parent.RUN / side
    proof = read(folder / 'fit.json')
    expected = dict(status=f'{parent.STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=PARENT_COMMIT,
                    source_role='U_s', source_tx_reads=0, source_v_reads=0, target_reads=0,
                    backbone_run=route.parent.RUN, backbone_commit=route.PARENT_COMMIT,
                    arms=parent.ARMS, seed=parent.SEED, reference=route.CONTROLS[side],
                    fit_packets=stage.cache.FIT_COUNT, steps=stage.STEPS)
    if any(proof.get(k) != v for k, v in expected.items()):
        raise ValueError('Expected the lawful frozen coupled source head')
    payload = torch.load(folder / 'heads.pt', map_location='cpu', weights_only=True)
    if payload['proof'] != proof or set(payload['weights']) != set(parent.ARMS):
        raise ValueError('Invalid frozen coupled source head payload')
    device = torch.device('cuda')
    fixed = route.load_model(project, side, device)
    anchor = stage.matched.stage.load_anchor(project, side)
    model = NativeGainPhysical(fixed, anchor, coupled=True).to(device)
    model.steps.load_state_dict(payload['weights']['coupled'], strict=True)
    return fixed, anchor, NativeFixedDose(model)


@torch.no_grad()
def smoke(rt, side, source_ids, model, teacher):
    fit_ids, _ = stage.cache.previous.fit_and_used(np.asarray(source_ids))
    clean, raw, clean_logits, raw_logits = stage.cache.load_fit(rt, side, fit_ids, torch.device('cuda'))
    n = stage.FIT_BATCH[side]
    raw = raw[:n]
    logits = teacher(torch.cat((clean[:n], raw)))
    torch.testing.assert_close(logits, torch.cat((clean_logits[:n], raw_logits[:n])), rtol=1.e-5, atol=1.e-5)
    natively = raw if side == 'lora' else pair(raw)
    reference, fitted, directions, waves, valid = model.readouts(raw)
    restored = model.model(natively)
    torch.testing.assert_close(fitted if side == 'lora' else pair(fitted), restored, rtol=0, atol=0)
    reconstruction = (fitted - reference - directions['joint']).abs() / rms(reference)
    if not bool(valid & (reconstruction.max() < 3.e-6)):
        raise ValueError('The two contributions do not reconstruct the frozen learned edit')
    output = model(natively, 'joint_50')
    if output.shape != natively.shape or output.dtype != natively.dtype:
        raise ValueError('Fixed-dose output does not use the registered native grid')
    for wave, (_, dose) in zip(waves, DOSES.values(), strict=True):
        amplitude = (wave - reference).abs().square().mean(-1, keepdim=True).sqrt() / rms(reference)
        if not bool((amplitude <= dose + 1.e-6).all()):
            raise ValueError('A fixed dose exceeded its registered RMS extent')
    print('PRACTICAL_COMPONENT_DOSE_SMOKE', side, 'PASS', flush=True)


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Expected the registered fixed-dose GPU')
    numerical_policy()
    _, ids, _ = route.joint.window_screen.source_with_spawn_path(rt, side)
    teacher = route.joint.source_teacher(rt, side)
    fixed, anchor, model = load_source_model(project, side)
    smoke(rt, side, ids, model, teacher)
    frozen_doses = {key:list(value) for key, value in DOSES.items()}
    write(root / side / 'fit.json', dict(status=f'{STATUS}_FIXED', dataset=side, steps=0,
          source_v_reads=0, source_tx_reads=0, target_reads=0, code_commit=rt['code_commit'],
          parent_run=parent.RUN, parent_commit=PARENT_COMMIT, doses=frozen_doses))

    def readouts(native):
        raw = complex_iq(native) if native.ndim == 3 else native
        _, _, _, waves, valid = model.readouts(raw)
        return (*waves, valid)

    stage.predict_v(rt, project, side, fixed, anchor, DOSES, teacher, modes=MODES,
                   cached_modes=parent.MODES, parent_run=parent.RUN, parent_commit=PARENT_COMMIT,
                   parent_frozen=parent.frozen, native_prediction=readouts)


def frozen(root, side, code):
    proof = read(root / side / 'fit.json')
    expected = dict(status=f'{STATUS}_FIXED', dataset=side, parent_run=parent.RUN, parent_commit=PARENT_COMMIT,
                    doses={key:list(value) for key,value in DOSES.items()}, source_tx_reads=0)
    if any(proof.get(key) != value for key, value in expected.items()):
        raise ValueError('The registered fixed readouts were not set before prediction')
    return stage.matched.frozen(root, side, code, modes=MODES, steps=0, cases=stage.VIEWS, count=stage.COUNT)


def available_repairs(predictions, truth):
    ref = predictions[:, MODES.index('full')] == truth[None]
    bank = predictions[:, -len(DOSES):] == truth[None, None]
    repair = ~ref & bank.any(1)
    risk = ref & (~bank).any(1)
    return {name:dict(reference_errors=int((~ref[i]).sum()), potential_repairs=int(repair[i].sum()),
                      reference_correct_harmed_by_some_dose=int(risk[i].sum()))
            for i, name in enumerate(stage.VIEWS)}


def score(runtime):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root / 'state.json')['status'] != f'{STATUS}_FROZEN':
        raise ValueError('Both full dose predictions must freeze before CPU truth')
    complete = {side:frozen(root, side, rt['code_commit']) for side in GPUS}
    for side, (ids, rx, days, predictions, errors) in complete.items():
        truth = validation.source_truth(project, side, ids, rx)
        compare = {}
        for candidate in DOSES:
            modes = ('full', 'half_strength_merge', 'coupled', candidate)
            indexes = [MODES.index(mode) for mode in modes]
            result = summarize(predictions[:, indexes], truth, rx, days, modes, draws=2000, seed=stage.matched.SEED)
            compare[candidate] = dict(scores=result, passes=parent.replication.panel.parent.stage.qualifies(result))
        cases = stage.matched.report_cases(predictions, truth, errors, modes=MODES, cases=stage.VIEWS)
        write(root / side / 'source-scores.json', dict(status=f'{STATUS}_SCORED', dataset=side, truth_last=True,
              target_reads=0, comparisons=compare, diagnostic_oracle=available_repairs(predictions, truth), cases=cases))


def dispatch(runtime):
    rt, _, root = spec(runtime)
    route.joint.window_screen.run_workers(runtime, run=RUN, module=MODULE, gpus=GPUS)
    atomic = route.joint.training.write_atomic
    try:
        for side in GPUS:
            frozen(root, side, rt['code_commit'])
        atomic(root / 'state.json', dict(status=f'{STATUS}_FROZEN', target_reads=0))
        with (root / 'score.log').open('x', encoding='utf-8') as log:
            subprocess.run([sys.executable, '-u', '-m', MODULE, 'score', str(runtime)], check=True,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT)
        reports = {side:read(root / side / 'source-scores.json') for side in GPUS}
        if any(s['status'] != f'{STATUS}_SCORED' or not s['truth_last'] for s in reports.values()):
            raise ValueError('Missing independent fixed-dose scores')
    except (OSError, ValueError, subprocess.SubprocessError):
        atomic(root / 'state.json', dict(status=f'{STATUS}_SCORING_FAILED', target_reads=0))
        raise
    passing = {mode:{side:s['comparisons'][mode]['passes'] for side,s in reports.items()} for mode in DOSES}
    atomic(root / 'state.json', dict(status=f'{STATUS}_SCORED', truth_last=True, target_reads=0, passes=passing))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker', 'score'):
        command = actions.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name == 'worker':
            command.add_argument('side', choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch': dispatch, 'worker': worker, 'score': score}[args.pop('action')](**args)
