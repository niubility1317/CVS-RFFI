"""Test a blind channel inverse and its full cascade on matched native Practical IQ."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.pamf_lora_main import unified_channel_structure_source as matched
from experiments.pamf_lora_main import unified_hard_pair_curriculum as risk
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_native_channel_inverse import NativeInverseCascade
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261201-phase1-unified-native-practical-inverse-source-s2026120361-r01'
MODULE = 'experiments.pamf_lora_main.unified_channel_inverse_source'
SEED, SHAPE_STEPS, READOUT_STEPS = 2026120361, 240, 240
STEPS = SHAPE_STEPS + READOUT_STEPS
GPUS, BATCH = matched.GPUS, matched.BATCH
VIEWS, COUNT = matched.VIEWS, matched.stage.COUNT
MODES = ('direct', 'full', 'inverse', 'cascade')
read, write = matched.read, matched.write
route, pre, cache = matched.route, matched.pre, matched.cache


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected the immutable native inverse experiment')
    return rt, project, root


def fit(rt, side, ids, model, teacher):
    started = time.monotonic()
    folder = Path(rt['run_root']) / side
    device = next(model.parameters()).device
    fit_ids, _ = cache.previous.fit_and_used(np.asarray(ids))
    clean, practical, clean_logits, received_logits = cache.load_fit(rt, side, fit_ids, device)
    batch = BATCH[side]
    with torch.no_grad():
        raw = practical[:batch]
        native = pair(raw) if side == 'wisig' else raw
        inverse, result, valid = model.readouts(raw)
        if not bool(valid):
            raise FloatingPointError('Initial inverse produced invalid waveforms')
        torch.testing.assert_close(inverse, raw, rtol=0, atol=0)
        fixed, _ = model.full(raw)
        torch.testing.assert_close(result, fixed, rtol=0, atol=0)
        output = model(native)
        if output.shape != native.shape or output.dtype != native.dtype:
            raise ValueError('Inverse changed the native IQ format')
        logits = teacher(torch.cat((clean[:batch], raw)))
        torch.testing.assert_close(logits, torch.cat((clean_logits[:batch], received_logits[:batch])),
                                   rtol=1.e-5, atol=1.e-5)
    print('CHANNEL_INVERSE_NATIVE_SMOKE', side, 'PASS', flush=True)
    clean_panel = clean[::5]
    prepared = time.monotonic()

    def shape_loss(indices):
        control = clean_panel[indices % len(clean_panel)]
        raw = torch.cat((practical[indices], control))
        restored, keep = model.precondition(raw).chunk(2)
        return matched.waveform_error(restored, clean[indices]).mean() + .20 * pre.drift(keep, control).mean() / (.05 ** 2)

    route.joint.optimizer.train_steps(model.inverse, shape_loss, device, size=len(fit_ids), batch=batch,
                                     steps=SHAPE_STEPS, seed=SEED, lr=.0003, label='inverse-shape', dataset=side)
    torch.cuda.synchronize()
    shape_done = time.monotonic()

    labels = clean_logits.argmax(1)
    confidence = clean_logits.softmax(1).amax(1)
    with torch.no_grad():
        fixed_wave = torch.cat([pre.branch_waveform(model.model, x, model.anchor) for x in practical.split(batch)])
        fixed_scores = torch.cat([teacher(x) for x in fixed_wave.split(batch)])
        fixed_clean = torch.cat([pre.branch_waveform(model.model, x, model.anchor) for x in clean_panel.split(batch)])
    bad = fixed_scores.argmax(-1) != labels
    sampler = risk.failure_sampler(np.asarray(bad.cpu().tolist(), dtype=bool))
    low_slot = risk.LOW_URBAN_SLOT
    low_urban = torch.arange(len(fit_ids), device=device) % (len(VIEWS) - 1) == low_slot
    reference_ready = time.monotonic()

    def readout_loss(indices):
        clean_rows = indices % len(clean_panel)
        control = clean_panel[clean_rows]
        raw = torch.cat((practical[indices], control))
        aligned, result, valid = model.readouts(raw)
        if not bool(valid):
            raise FloatingPointError('Nonfinite native inverse training')
        corrected, identity = aligned.chunk(2)
        restored, retained = result.chunk(2)
        scores = teacher(restored)
        recognize = risk.recognition_loss(scores[None], fixed_scores[indices][None], labels[indices],
                                          confidence[indices], low_urban[indices][None])
        waveform = matched.waveform_error(corrected, clean[indices]).mean()
        stable = pre.drift(restored, fixed_wave[indices]) * ~bad[indices]
        preservation = (pre.drift(identity, control).mean() + pre.drift(retained, fixed_clean[clean_rows]).mean())
        return recognize + .60 * waveform + .06 * stable.mean() / (.10 ** 2) + .25 * preservation / (.05 ** 2)

    route.joint.optimizer.train_steps(model.inverse, readout_loss, device, size=len(fit_ids), batch=batch,
                                     steps=READOUT_STEPS, seed=SEED+1, lr=.00012, label='inverse-readout',
                                     dataset=side, sample_indices=sampler)
    torch.cuda.synchronize()
    model.eval().requires_grad_(False)
    proof = dict(status='SOURCE_NATIVE_INVERSE_FROZEN', dataset=side, code_commit=rt['code_commit'],
                 source_role='U_s', fit_packets=len(fit_ids), fit_cases=list(VIEWS[1:]), steps=STEPS,
                 shape_steps=SHAPE_STEPS, low_urban_packets=int(low_urban.sum()),
                 readout_steps=READOUT_STEPS, source_tx_reads=0, source_v_reads=0, target_reads=0,
                 reader_updated=False, parameters=sum(p.numel() for p in model.inverse.parameters()),
                 anchors=route.CONTROLS[side], preparation_seconds=prepared-started,
                 shape_training_seconds=shape_done-prepared, reference_seconds=reference_ready-shape_done,
                 readout_training_seconds=time.monotonic()-reference_ready)
    with (folder/'heads.pt').open('xb') as stream:
        torch.save(dict(proof=proof, weights=model.inverse.state_dict()), stream)
    write(folder/'fit.json', proof)


def worker(runtime, side):
    rt, project, _ = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected physical GPU for channel inverse')
    numerical_policy()
    torch.manual_seed(SEED)
    _, ids, _ = route.joint.window_screen.source_with_spawn_path(rt, side)
    teacher = route.joint.source_teacher(rt, side)
    fixed = route.load_model(project, side, torch.device('cuda'))
    model = NativeInverseCascade(fixed, matched.stage.load_anchor(project, side)).cuda().eval()
    fit(rt, side, ids, model, teacher)

    def native_prediction(native):
        raw = complex_iq(native) if side == 'wisig' else native
        baseline, valid = model.full(raw)
        inverse, cascade, ok = model.readouts(raw)
        return baseline, inverse, cascade, valid & ok

    matched.predict_v(rt, project, side, model, (), teacher, modes=MODES, cases=VIEWS, count=COUNT,
                      native_prediction=native_prediction)


def frozen(root, side, code):
    fit_proof = read(root/side/'fit.json')
    if fit_proof['fit_cases'] != list(VIEWS[1:]) or fit_proof['source_tx_reads'] != 0:
        raise ValueError('Expected a Practical-only fit on hidden-TX source U')
    return matched.frozen(root, side, code, modes=MODES, steps=STEPS, cases=VIEWS, count=COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root/'state.json')['status'] != 'SOURCE_CHANNEL_INVERSE_FROZEN':
        raise ValueError('Source labels require both prediction freezes and independent CPU scoring')
    evaluated = {side:frozen(root, side, rt['code_commit']) for side in GPUS}
    for side, (ids, rx, days, prediction, errors) in evaluated.items():
        truth = matched.validation.source_truth(project, side, ids, rx)
        practical = summarize(prediction, truth, rx, days, MODES, draws=2000, seed=matched.SEED)
        cases = matched.report_cases(prediction, truth, errors, modes=MODES, cases=VIEWS)
        for row in cases.values():
            row['cascade_paired'] = row.pop('structured_paired')
        write(root/side/'source-scores.json', dict(status='SOURCE_CHANNEL_INVERSE_SCORED', dataset=side,
              truth_last=True, target_reads=0, practical=practical, cases=cases))


def dispatch(runtime):
    rt, _, root = spec(runtime)
    route.joint.window_screen.run_workers(runtime, run=RUN, module=MODULE, gpus=GPUS)
    atomic = route.joint.training.write_atomic
    try:
        for side in GPUS:
            frozen(root, side, rt['code_commit'])
        atomic(root/'state.json', dict(status='SOURCE_CHANNEL_INVERSE_FROZEN', target_reads=0))
        with (root/'score.log').open('x', encoding='utf-8') as log:
            subprocess.run([sys.executable,'-u','-m',MODULE,'score',str(runtime)], check=True,
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=''), stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT)
        results = {side:read(root/side/'source-scores.json') for side in GPUS}
        if any(r['status'] != 'SOURCE_CHANNEL_INVERSE_SCORED' or not r['truth_last'] for r in results.values()):
            raise ValueError('Incomplete channel inverse comparison')
    except (OSError, ValueError, subprocess.SubprocessError):
        atomic(root/'state.json', dict(status='SOURCE_CHANNEL_INVERSE_SCORING_FAILED', target_reads=0))
        raise
    atomic(root/'state.json', dict(status='SOURCE_CHANNEL_INVERSE_SCORED', truth_last=True, target_reads=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch','worker','score'):
        command = actions.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name == 'worker':
            command.add_argument('side', choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch':dispatch,'worker':worker,'score':score}[args.pop('action')](**args)
