"""Fit and calibrate a native phase rule from matched source U counterfactuals."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.pamf_lora_main import unified_stage_tail_cascade_source as cascade
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_crossband_spectral_source import predict_cached
from experiments.pamf_lora_main.unified_phase_risk import MAX_RISK_SCORE, PracticalPhaseRiskRecovery, phase_features
from experiments.pamf_lora_main.unified_practical_dual_exchange import PracticalDualExchange
from experiments.pamf_lora_main.unified_stage_tail_cascade import stage_transfer
from experiments.pamf_lora_main.unified_teacher_gradient_probe import smooth_margin
from experiments.pamf_restoration.models import pair


RUN = '20261202-phase1-unified-practical-phase-risk-source-s2026122341-r01'
MODULE = 'experiments.pamf_lora_main.unified_phase_risk_source'
STATUS = 'SOURCE_PRACTICAL_PHASE_RISK'
SEED, STEPS, LR, TRAIN_BATCH = 2026122341, 420, .0007, 96
THRESHOLDS = (0., .005, .01, .02, .05, .10, .20, .35, .60, 1., MAX_RISK_SCORE)
TRUST = .80
GPUS = {'lora': 3, 'wisig': 1}
READOUTS = ('reference_phase_half', 'phase_risk_calibrated')
recent, lag, stage, route, read, write = cascade.recent, cascade.lag, cascade.stage, cascade.route, cascade.read, cascade.write
MODES = (*recent.MODES, *READOUTS)


class PhaseEvidence(NamedTuple):
    features: torch.Tensor
    utility: torch.Tensor
    old_hit: torch.Tensor
    new_hit: torch.Tensor
    packet: torch.Tensor
    low: torch.Tensor
    clean: torch.Tensor


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project/'runs'/RUN:
        raise ValueError('Expected the immutable source phase-risk run')
    return rt, project, root


def phase_utility(old, new, labels):
    moved = new.argmax(1) == labels
    base = old.argmax(1) == labels
    new_margin = smooth_margin(new, labels)
    old_margin = smooth_margin(old, labels)
    distance = .5 * ((new_margin / .25).tanh() - (old_margin / .25).tanh())
    return (moved.float() - base.float()) + distance, base, moved


@torch.no_grad()
def demonstrate(model, frames, labels, low, teacher, batch):
    evidence = []
    packets = torch.arange(len(labels), device=labels.device)
    for i, frame in enumerate(frames):
        clean = i == 2
        ids = packets[::5] if clean else packets
        if len(ids) != len(frame.received):
            raise ValueError('Physical U order differs from the registered views')
        is_low = torch.zeros(len(ids), dtype=torch.bool, device=ids.device) if clean else low[i]
        for rows in ids.split(batch):
            start = int(rows[0]) // (5 if clean else 1)
            stop = start + len(rows)
            raw, ref = frame.received[start:stop], frame.reference[start:stop]
            staged, valid = model.staged.selected(raw)
            moved = stage_transfer(ref, staged, 1., 0.)
            features = phase_features(raw, ref, staged)
            scores = teacher(torch.cat((staged, moved)))
            if not bool(valid & features.isfinite().all() & scores.isfinite().all()):
                raise FloatingPointError('Nonfinite source phase counterfactual')
            utility, old_hit, new_hit = phase_utility(*scores.chunk(2), labels[rows])
            evidence.append(PhaseEvidence(features, utility, old_hit, new_hit, rows,
                                          is_low[start:stop], torch.full_like(old_hit, clean)))
    return PhaseEvidence(*(torch.cat(items) for items in zip(*evidence, strict=True)))


@torch.no_grad()
def calibrate(estimate, old, new, trusted, low, clean, label, classes):
    trials = []
    correct_delta = new.to(torch.int8) - old.to(torch.int8)
    low_trusted = low & trusted
    low_counts = torch.bincount(label[low_trusted], minlength=classes)
    for threshold in THRESHOLDS:
        active = estimate > threshold
        realized = correct_delta * active * trusted
        repairs = int((realized > 0).sum())
        harms = int((realized < 0).sum())
        low_delta = torch.zeros(classes, dtype=torch.int32, device=label.device)
        low_delta.scatter_add_(0, label, (realized * low_trusted).to(torch.int32))
        low_min = float((100. * low_delta / low_counts.clamp_min(1)).amin())
        clean_net, unknown = int(realized[clean].sum()), int((active & ~trusted).sum())
        allowed = clean_net >= 0 and low_min >= -1.
        trials.append(dict(threshold=threshold, active=int(active.sum()), repairs=repairs, harms=harms,
            clean_net=clean_net, low_net=int(low_delta.sum()), worst_low_pseudo_group_pp=low_min,
            uncertain=unknown, allowed=allowed, utility=repairs - 2*(harms + unknown)))
    best = max((trial for trial in trials if trial['allowed']),
               key=lambda trial: (trial['utility'], -trial['active'], trial['threshold']))
    return best, trials


@torch.no_grad()
def smoke(model, side, first, teacher, guide):
    width = stage.BATCH[side]
    raw = first.received[:width]
    native = raw if side == 'lora' else pair(raw)
    wave = model(native)
    expected = model.staged(native)
    if wave.shape != native.shape or wave.dtype != native.dtype:
        raise ValueError('Phase preservation changed native input/output')
    torch.testing.assert_close(wave, expected, rtol=1.e-5, atol=1.e-6)
    logits = teacher(first.reference[:width])
    torch.testing.assert_close(logits, guide[0][0, :width], rtol=1.e-5, atol=1.e-5)
    print('PHASE_RISK_SOURCE_SMOKE', side, 'PASS', flush=True)


def fit(rt, project, folder, side, source, ids, spawn, fixed, anchor, teacher):
    frames, guide, timings = lag.prepare(rt, side, source, ids, spawn, fixed, anchor, teacher, folder)
    half = cascade.load_half_stage(project, side, fixed, anchor)
    model = PracticalPhaseRiskRecovery(PracticalDualExchange(fixed, anchor).cuda(), half).cuda()
    smoke(model, side, frames[0], teacher, guide)
    labels, confidence, low = guide[1], guide[2], guide[-1]
    started = time.monotonic()
    evidence = demonstrate(model, frames, labels, low, teacher, stage.BATCH[side])
    order = np.random.default_rng(SEED).permutation(len(labels))
    held_ids = torch.tensor(order[:len(order)//5].tolist(), device=labels.device)
    held = torch.isin(evidence.packet, held_ids)
    trust = confidence[evidence.packet] >= TRUST
    train = (~held & trust).nonzero().flatten()
    groups = labels[evidence.packet]
    counts = torch.bincount(groups[train], minlength=guide[0].shape[-1])
    balance = (counts.sum() / (len(counts) * counts.clamp_min(1))).sqrt().clamp(.5, 2.)
    weights = confidence[evidence.packet] * balance[groups] * (1. + 2. * (evidence.old_hit != evidence.new_hit))
    weights = weights * (1. + .5 * evidence.low)
    precompute = time.monotonic() - started
    print('PHASE_RISK_SOURCE_EVIDENCE', side, len(train), int(held.sum()), flush=True)

    def objective(rows):
        at = train[rows]
        predicted = model.risk(evidence.features[at])
        errors = F.smooth_l1_loss(predicted, evidence.utility[at], beta=.10, reduction='none')
        return (errors * weights[at]).sum() / weights[at].sum()

    started = time.monotonic()
    route.joint.optimizer.train_steps(model.risk, objective, labels.device, size=len(train), batch=TRAIN_BATCH,
        steps=STEPS, seed=SEED, lr=LR, label='phase-risk', dataset=side)
    torch.cuda.synchronize()
    training_seconds = time.monotonic() - started
    model.eval().requires_grad_(False)
    with torch.no_grad():
        estimate = model.risk(evidence.features[held])
        if not bool(estimate.isfinite().all()):
            raise FloatingPointError('Invalid held-out phase utility')
        best, trials = calibrate(estimate, evidence.old_hit[held], evidence.new_hit[held], trust[held],
            evidence.low[held], evidence.clean[held], groups[held], len(counts))
        model.threshold.fill_(best['threshold'])
    proof = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=rt['code_commit'], source_role='U_s',
        source_tx_reads=0, source_v_reads=0, target_reads=0, seed=SEED, steps=STEPS, fit_packets=len(labels),
        held_packets=len(held_ids), trusted_fit_views=len(train), parameters=sum(p.numel() for p in model.risk.parameters()),
        half_commit=cascade.archive.MERGE_COMMIT, threshold=best['threshold'], calibration=best,
        threshold_trials=trials, precompute_seconds=precompute, training_seconds=training_seconds,
        native_smoke=True, **timings)
    with (folder/'head.pt').open('xb') as stream:
        torch.save(dict(proof=proof, weights=model.risk.state_dict()), stream)
    write(folder/'fit.json', proof)
    print('PHASE_RISK_SOURCE_FIT', side, best['threshold'], best['repairs'], best['harms'], flush=True)
    return model


def fit_frozen(folder, side, code):
    proof = read(folder/'fit.json')
    expected = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=code, source_role='U_s',
        source_tx_reads=0, source_v_reads=0, target_reads=0, seed=SEED, steps=STEPS, fit_packets=stage.cache.FIT_COUNT,
        half_commit=cascade.archive.MERGE_COMMIT, native_smoke=True, real_cache_replay=True)
    if any(proof.get(key) != value for key, value in expected.items()) or proof['threshold'] not in THRESHOLDS:
        raise ValueError('Expected the frozen source-only phase risk calibration')


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected GPU for phase risk')
    if not (project/'runs'/lag.CACHE_RUN/side/'source-u-contexts.pt').is_file():
        raise FileNotFoundError('Expected registered source U cache')
    numerical_policy()
    torch.manual_seed(SEED)
    source, ids, spawn = route.joint.window_screen.source_with_spawn_path(rt, side)
    fixed, teacher = route.load_model(project, side, 'cuda'), route.joint.source_teacher(rt, side)
    anchor = stage.matched.stage.load_anchor(project, side)
    folder = root/side
    model = fit(rt, project, folder, side, source, ids, spawn, fixed, anchor, teacher)
    fit_frozen(folder, side, rt['code_commit'])
    prior_root = project/'runs'/recent.RUN
    if read(prior_root/'state.json')['status'] != f'{recent.STATUS}_SCORED':
        raise ValueError('Expected registered frozen source V controls')
    controls = recent.frozen(prior_root, side, cascade.RECENT_COMMIT)
    predict_cached(rt, project, folder, side, model, teacher, controls, recent.MODES, READOUTS,
        reference_run=recent.RUN, case_log='PHASE_RISK_SOURCE_CASE')


def frozen(root, side, code):
    fit_frozen(root/side, side, code)
    return stage.matched.frozen(root, side, code, modes=MODES, steps=STEPS, cases=stage.VIEWS, count=stage.COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root/'state.json')['status'] != f'{STATUS}_FROZEN':
        raise ValueError('Source scoring requires both complete blind phase-risk matrices')
    complete = {side: frozen(root, side, rt['code_commit']) for side in GPUS}
    for side, (ids, rx, days, pred, errors) in complete.items():
        truth = lag.parent.gain.validation.source_truth(project, side, ids, rx)
        comparisons = {}
        for i, name in enumerate(READOUTS):
            modes = ('full', 'half_strength_merge', *READOUTS[:i+1])
            result = summarize(pred[:, [MODES.index(key) for key in modes]], truth, rx, days, modes, draws=2000, seed=SEED)
            comparisons[name] = dict(scores=result, passes=cascade.archive.panel.parent.stage.qualifies(result))
        write(root/side/'source-scores.json', dict(status=f'{STATUS}_SCORED', dataset=side, truth_last=True,
            target_reads=0, comparisons=comparisons))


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
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        scores = {side: read(root/side/'source-scores.json') for side in GPUS}
        if any(result['status'] != f'{STATUS}_SCORED' or not result['truth_last'] for result in scores.values()):
            raise ValueError('Missing independent phase-risk source scores')
    except (OSError, ValueError, subprocess.SubprocessError):
        atomic(root/'state.json', dict(status=f'{STATUS}_SCORING_FAILED', target_reads=0))
        raise
    passes = {name: {side: r['comparisons'][name]['passes'] for side, r in scores.items()} for name in READOUTS}
    atomic(root/'state.json', dict(status=f'{STATUS}_SCORED', target_reads=0, truth_last=True, passes=passes))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for action in ('dispatch', 'worker', 'score'):
        command = commands.add_parser(action)
        command.add_argument('runtime', type=Path)
        if action == 'worker':
            command.add_argument('side', choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch': dispatch, 'worker': worker, 'score': score}[args.pop('action')](**args)
