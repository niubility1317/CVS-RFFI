"""Fit and validate a continuous native recovery using observable teacher actions."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.pamf_lora_main import unified_multiscale_repair_source as previous
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_observable_repair import (
    ACTIONS, SEGMENTS, RMS_LIMIT, ObservableRepair, observation_context, synthesize,
)
from experiments.pamf_lora_main.unified_practical_dual_exchange import PracticalDualExchange
from experiments.pamf_lora_main.unified_teacher_gradient_probe import smooth_margin
from experiments.pamf_restoration.models import pair


RUN = '20261202-phase1-unified-practical-observable-repair-source-s2026122251-r01'
MODULE = 'experiments.pamf_lora_main.unified_observable_repair_source'
STATUS = 'SOURCE_PRACTICAL_OBSERVABLE_REPAIR'
PARENT_COMMIT = 'f277f41c183e19fc90c3f9f8f99b61abecdb2292'
SEED, STEPS, LR, BATCH = 2026122251, 480, .001, 64
GPUS = {'lora': 5, 'wisig': 7}
LEVELS = (.03, .09, RMS_LIMIT)
READOUTS = ('observable_continuous', 'observable_calibrated')
MODES = (*previous.MODES, *READOUTS)
lag, stage, route, read, write = previous.lag, previous.stage, previous.route, previous.read, previous.write
crossband = previous.crossband
policy_fit = previous.previous
TRUST = policy_fit.TEACHER_CONFIDENCE


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected an immutable observable-repair run')
    return rt, project, root


@torch.no_grad()
def projected_choices(teacher, anchor, basis, labels, confidence):
    """Find real repairs in the exact coefficient space used by the model."""
    scale = rms(anchor)
    with torch.enable_grad():
        zero = anchor.real.new_zeros((len(anchor), len(ACTIONS), SEGMENTS)).requires_grad_(True)
        logits = teacher(anchor + scale * synthesize(basis, zero))
        margin = smooth_margin(logits, labels)
        gradient, = torch.autograd.grad(margin.sum(), zero)
    if not bool(logits.isfinite().all() & gradient.isfinite().all()):
        raise FloatingPointError('Nonfinite source teacher projection')
    direction = synthesize(basis, gradient)
    coefficient_cap = .80 / gradient.abs().amax((1, 2), keepdim=True).clamp_min(1.e-8)
    steps = [gradient * (strength / rms(direction)[:, None]).minimum(coefficient_cap) for strength in LEVELS]
    signals = [anchor + ObservableRepair.edit(anchor, basis, step) for step in steps]
    scores = teacher(torch.cat(signals)).unflatten(0, (len(steps), len(anchor))).transpose(0, 1)
    if not bool(scores.isfinite().all()):
        raise FloatingPointError('Nonfinite source teacher candidate scores')
    sizes = torch.cat(tuple(rms(out - anchor) / scale for out in signals), dim=1)
    selected, _ = policy_fit.teacher_choices(logits.detach(), scores, labels, confidence, sizes)
    choices = torch.stack((torch.zeros_like(gradient), *steps), dim=1)
    return choices[torch.arange(len(anchor), device=anchor.device), selected], selected


@torch.no_grad()
def build_contexts(frames, guidance, teacher, side):
    base, labels, confidence, _, _ = guidance
    prepared, teachers, options, findings = [], [], [], []
    for view, frame in enumerate(frames):
        chunks = []
        selected = torch.zeros(len(frame.received), dtype=torch.long, device=frame.received.device)
        coefficient = frame.received.real.new_zeros((len(frame.received), len(ACTIONS), SEGMENTS))
        if view < 2:
            hard = (base[view].argmax(1) != labels) & (confidence >= TRUST)
        for begin in range(0, len(frame.received), stage.BATCH[side]):
            section = slice(begin, begin+stage.BATCH[side])
            raw, anchor, alternate = (wave[section] for wave in frame)
            basis, features = observation_context(raw, anchor, alternate)
            chunks.append(features)
            if view < 2:
                rows = hard[section].nonzero(as_tuple=True)[0]
                if len(rows):
                    idx = begin + rows
                    coeff, actions = projected_choices(teacher, anchor[rows], basis[rows], labels[idx], confidence[idx])
                    coefficient[idx] = coeff
                    selected[idx] = actions
        tensors = torch.cat(chunks)
        if not bool(tensors.isfinite().all()):
            raise FloatingPointError('Nonfinite observable context')
        prepared.append(tensors)
        if view < 2:
            teachers.append(coefficient)
            options.append(selected)
            findings.append(dict(hard=int(hard.sum()), selected=torch.bincount(selected[hard], minlength=4).cpu().tolist()))
            print('OBSERVABLE_REPAIR_DEMONSTRATIONS', side, view, findings[-1], flush=True)
    return torch.stack(prepared[:2]), prepared[2], torch.stack(teachers), torch.stack(options), findings


@torch.no_grad()
def calibrate(model, frames, teacher, base, labels, confident, observed, clean_features, held, clean_mask):
    probabilities, full_hits, soft_hits = [], [], []
    for view, frame in enumerate(frames[:2]):
        prob, full, soft = [], [], []
        for rows in held.split(16):
            raw, anchor, alternate = (wave[rows] for wave in frame)
            basis, _ = observation_context(raw, anchor, alternate)
            coef, logit = model.predict(observed[view, rows])
            active = logit.sigmoid()
            edit = model.edit(anchor, basis, coef)
            scores = teacher(torch.cat((anchor + edit, anchor + active * edit))).unflatten(0, (2, len(rows)))
            decisions = scores.argmax(-1) == labels[rows]
            prob.append(active.flatten())
            full.append(decisions[0])
            soft.append(decisions[1])
        probabilities.append(torch.cat(prob))
        full_hits.append(torch.cat(full))
        soft_hits.append(torch.cat(soft))
    probability = torch.stack(probabilities)
    original = base[:, held].argmax(-1) == labels[held]
    full = torch.stack(full_hits)
    soft = torch.stack(soft_hits)
    trusted = confident[held] >= TRUST
    _, clean_logits = model.predict(clean_features[clean_mask])
    outcome = torch.stack((original, full), dim=-1)
    best, trials = policy_fit.calibrate(probability, torch.ones_like(original, dtype=torch.long), outcome, trusted,
                                       clean_logits.sigmoid().flatten())
    return best, trials, dict(
        full_repairs=int((~original & full & trusted).sum()), full_harms=int((original & ~full & trusted).sum()),
        continuous_repairs=int((~original & soft & trusted).sum()), continuous_harms=int((original & ~soft & trusted).sum()))


def fit(rt, side, source, ids, spawn, fixed, anchor, teacher):
    folder = Path(rt['run_root']) / side
    frames, guide, timings = lag.prepare(rt, side, source, ids, spawn, fixed, anchor, teacher, folder)
    base, labels, confidence, _, low = guide
    model = ObservableRepair().cuda()
    wrapper = PracticalDualExchange(fixed, anchor).cuda().eval()
    wrapper.fusion = model
    sample = tuple(wave[:stage.BATCH[side]] for wave in frames[0])
    native = sample[0] if side == 'lora' else pair(sample[0])
    expected = sample[1] if side == 'lora' else pair(sample[1])
    with torch.no_grad():
        torch.testing.assert_close(wrapper(native), expected, rtol=1.e-5, atol=1.e-6)
        for restored in model.readouts(*sample):
            torch.testing.assert_close(restored, sample[1], rtol=0, atol=0)
    print('OBSERVABLE_REPAIR_SMOKE', side, 'PASS', flush=True)

    start = time.monotonic()
    features, clean, coefficients, assignments, demos = build_contexts(frames, guide, teacher, side)
    torch.cuda.synchronize()
    demo_seconds = time.monotonic() - start
    order = np.random.default_rng(SEED).permutation(len(labels))
    count = len(order) // 5
    device = labels.device
    held, train = (torch.tensor(rows.tolist(), device=device, dtype=torch.long) for rows in (order[:count], order[count:]))
    clean_ids = torch.arange(0, len(labels), 5, device=device)
    if len(clean_ids) != len(clean):
        raise ValueError('Clean cache disagrees with the matched physical-packet role')
    clean_mask = torch.isin(clean_ids, held)
    clean_train = clean[~clean_mask]
    found = assignments[:, train].ne(0).any(0).cpu().tolist()
    sampler = lag.parent.dual.risk.failure_sampler(np.asarray(found, dtype=bool))

    def objective(rows):
        idx = train[rows]
        n = len(idx)
        practical = features[:, idx].flatten(0, 1)
        predicted, enable = model.predict(torch.cat((practical, clean_train[rows % len(clean_train)])))
        planned = coefficients[:, idx].flatten(0, 1).flatten(1)
        estimated = predicted[:2*n].flatten(1)
        repair = assignments[:, idx].flatten().ne(0)
        requested = torch.cat((repair, torch.zeros(n, device=device, dtype=torch.bool)))
        weight = 1. + .5 * low[:, idx].flatten()
        gate = F.binary_cross_entropy_with_logits(enable.flatten(), requested.float(),
                weight=torch.cat((weight, torch.ones(n, device=device))))
        regression = (estimated - planned).square().mean(1) / planned.square().mean(1).clamp_min(.015**2)
        angular = 1. - F.cosine_similarity(estimated, planned, dim=1, eps=.05)
        active_weight = weight * repair
        return gate + ((.75 * regression + .20 * angular) * active_weight).sum() / active_weight.sum().clamp_min(1.)

    start = time.monotonic()
    route.joint.optimizer.train_steps(model, objective, device, size=len(train), batch=BATCH, steps=STEPS,
        seed=SEED, lr=LR, label='observable-repair', dataset=side, sample_indices=sampler)
    torch.cuda.synchronize()
    train_seconds = time.monotonic() - start
    model.eval().requires_grad_(False)
    with torch.no_grad():
        best, trials, transfer = calibrate(model, frames, teacher, base, labels, confidence, features, clean, held, clean_mask)
        model.threshold.fill_(best['threshold'])
        counts = [int(assignments[:, rows].ne(0).sum()) for rows in (train, held)]
        target = coefficients[:, held].flatten(0, 1).flatten(1)
        predicted, _ = model.predict(features[:, held].flatten(0, 1))
        guided = assignments[:, held].flatten().ne(0)
        cosine = F.cosine_similarity(predicted.flatten(1), target, dim=1, eps=1.e-6)
        transfer['held_demonstration_median_coefficient_cosine'] = float(cosine[guided].median()) if bool(guided.any()) else None
    proof = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=rt['code_commit'],
        source_role='U_s', source_tx_reads=0, source_v_reads=0, target_reads=0, fit_packets=len(labels),
        steps=STEPS, seed=SEED, native_smoke=True, actions=list(ACTIONS), segments=SEGMENTS, rms_limit=RMS_LIMIT,
        chooser_fit_packets=len(train), calibration_packets=len(held), demonstrations_fit_held=counts,
        demonstration_seconds=demo_seconds, train_seconds=train_seconds, teacher_projection=demos, transfer=transfer,
        selected_threshold=best['threshold'], calibration=trials, parameters=sum(p.numel() for p in model.parameters()),
        **timings)
    with (folder / 'head.pt').open('xb') as stream:
        torch.save(dict(proof=proof, weights=model.state_dict()), stream)
    write(folder / 'fit.json', proof)
    return model


def fit_frozen(folder, side, code):
    proof = read(folder / 'fit.json')
    expect = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=code, source_role='U_s',
        source_tx_reads=0, source_v_reads=0, target_reads=0, fit_packets=stage.cache.FIT_COUNT, steps=STEPS,
        seed=SEED, native_smoke=True, actions=list(ACTIONS), segments=SEGMENTS, rms_limit=RMS_LIMIT, real_cache_replay=True)
    if (any(proof.get(k) != value for k, value in expect.items()) or
            proof.get('selected_threshold') not in policy_fit.THRESHOLDS):
        raise ValueError('Source V replay requires frozen observable action weights')


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected GPU for observable repair')
    if not (project / 'runs' / lag.CACHE_RUN / side / 'source-u-contexts.pt').is_file():
        raise FileNotFoundError('Registered source U contexts are required')
    numerical_policy()
    torch.manual_seed(SEED)
    source, ids, spawn = route.joint.window_screen.source_with_spawn_path(rt, side)
    fixed = route.load_model(project, side, 'cuda')
    teacher = route.joint.source_teacher(rt, side)
    anchor = stage.matched.stage.load_anchor(project, side)
    folder = root / side
    model = fit(rt, side, source, ids, spawn, fixed, anchor, teacher)
    fit_frozen(folder, side, rt['code_commit'])
    prior = project / 'runs' / previous.RUN
    if read(prior / 'state.json')['status'] != f'{previous.STATUS}_SCORED':
        raise ValueError('Expected the complete archived source V controls')
    controls = previous.frozen(prior, side, PARENT_COMMIT)
    crossband.predict_cached(rt, project, folder, side, model, teacher, controls,
                             previous.MODES, READOUTS, reference_run=previous.RUN, case_log='OBSERVABLE_REPAIR_SOURCE_CASE')


def frozen(root, side, code):
    fit_frozen(root / side, side, code)
    return stage.matched.frozen(root, side, code, modes=MODES, steps=STEPS, cases=stage.VIEWS, count=stage.COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root / 'state.json')['status'] != f'{STATUS}_FROZEN':
        raise ValueError('Source truth requires both blind prediction matrices')
    complete = {side: frozen(root, side, rt['code_commit']) for side in GPUS}
    baseline = ('full', 'fixed_half_dose', 'multiscale_half', 'multiscale_full', 'frame_additive')
    for side, (ids, rx, days, pred, errors) in complete.items():
        truth = lag.parent.gain.validation.source_truth(project, side, ids, rx)
        hits = pred == truth
        strong, alternate = (hits[:, MODES.index(name)] for name in ('full', 'other'))
        comparisons, coverage = {}, {}
        for i, name in enumerate(READOUTS):
            row = (*baseline, *READOUTS[:i+1])
            result = summarize(pred[:, [MODES.index(control) for control in row]], truth, rx, days, row,
                               draws=2000, seed=crossband.EVAL_SEED)
            comparisons[name] = dict(scores=result, passes=lag.parent.gain.replication.panel.parent.stage.qualifies(result))
            coverage[name] = lag.parent.gain.counts(strong, alternate, hits[:, MODES.index(name)][:, None])
        write(root / side / 'source-scores.json', dict(status=f'{STATUS}_SCORED', dataset=side, truth_last=True,
            target_reads=0, comparisons=comparisons, coverage=coverage,
            cases=stage.matched.report_cases(pred, truth, errors, modes=MODES, cases=stage.VIEWS)))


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
        scores = {side: read(root / side / 'source-scores.json') for side in GPUS}
        if any(s['status'] != f'{STATUS}_SCORED' or not s['truth_last'] for s in scores.values()):
            raise ValueError('Incomplete independent observable scores')
    except (OSError, ValueError, subprocess.SubprocessError):
        atomic(root / 'state.json', dict(status=f'{STATUS}_SCORING_FAILED', target_reads=0))
        raise
    passes = {name: {side: s['comparisons'][name]['passes'] for side, s in scores.items()} for name in READOUTS}
    atomic(root / 'state.json', dict(status=f'{STATUS}_SCORED', target_reads=0, truth_last=True, passes=passes))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='operation', required=True)
    for operation in ('dispatch', 'worker', 'score'):
        command = commands.add_parser(operation)
        command.add_argument('runtime', type=Path)
        if operation == 'worker':
            command.add_argument('side', choices=tuple(GPUS))
    options = vars(parser.parse_args())
    {'dispatch': dispatch, 'worker': worker, 'score': score}[options.pop('operation')](**options)
