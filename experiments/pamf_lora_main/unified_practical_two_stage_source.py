"""Fit a shortened native posterior with a real-gain prior guide on lawful source IQ."""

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
from experiments.pamf_lora_main import unified_gain_physical_source as parent
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_native_deep_adaptation import drift
from experiments.pamf_lora_main.unified_practical_stage_tuning import balanced_group_penalty
from experiments.pamf_lora_main.unified_practical_two_stage import NativeTwoStageBridge, PriorContext, TEACHER_STAGES, prior_context
from experiments.pamf_lora_main.unified_teacher_gradient_probe import smooth_margin
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261202-phase1-unified-practical-two-stage-source-s2026122121-r01'
MODULE = 'experiments.pamf_lora_main.unified_practical_two_stage_source'
STATUS = 'SOURCE_PRACTICAL_TWO_STAGE'
PARENT_COMMIT = '998fc1c380f64794785f483892213138bb40fed7'
GPUS = {'lora': 2, 'wisig': 5}
SEED, STEPS, LR = 2026122121, 480, 8.e-5
READOUTS = ('two_stage_warm', 'guide_disabled', 'two_stage_guided')
MODES = (*parent.MODES, *READOUTS)
stage, route, read, write = parent.stage, parent.route, parent.read, parent.write
validation = stage.matched.validation


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected the immutable Practical two-stage run')
    return rt, project, root


@torch.no_grad()
def source_contexts(fixed, values, local_center, teacher, batch):
    contexts, middle, reference, scores = [], [], [], []
    for raw in values.split(batch):
        local, _ = fixed.packet(raw, static_band=True)
        frame = fixed.physical.prepare_coarse(raw)
        final, measurement, valid, stages = fixed.physical.solve_prepared(
            frame, reuse_innovation=True, return_stages=True)
        base = torch.where(local_center, local, final)
        logits = teacher(base)
        if not bool(valid & local.isfinite().all() & logits.isfinite().all()):
            raise FloatingPointError('Invalid lawful reference source context')
        contexts.append(prior_context(frame, measurement, local))
        middle.append(torch.where(local_center, local, stages[TEACHER_STAGES[0]]))
        reference.append(base)
        scores.append(logits)
    combined = PriorContext(*(torch.cat(v) for v in zip(*contexts, strict=True)))
    return combined, torch.cat(middle), torch.cat(reference), torch.cat(scores)


def source_identity_loss(scores, base_scores, labels, confidence, clean_scores, clean_base):
    repeated = labels.expand_as(scores[..., 0]).reshape(-1)
    margin = smooth_margin(scores.flatten(0, 1), repeated).reshape_as(scores[..., 0])
    original = smooth_margin(base_scores.flatten(0, 1), repeated).reshape_as(margin)
    supported = confidence[None] >= .8
    correct = base_scores.argmax(-1) == labels[None]
    weights = (~correct & supported) * confidence[None]
    repair = (F.softplus(.5 - margin) * weights).sum() / weights.sum().clamp_min(1.e-8)
    protect = F.relu(original.clamp_max(.5) - margin - .03).square()
    groups = F.one_hot(labels, scores.shape[-1]).to(margin.dtype)
    keep = balanced_group_penalty(protect, (correct & supported).to(margin.dtype), groups)
    clean_labels = clean_base.argmax(1)
    boundary = smooth_margin(clean_base, clean_labels).clamp_max(.5)
    clean = F.softplus(4. * (boundary - smooth_margin(clean_scores, clean_labels))).mean() / 4.
    return .30 * repair + .50 * keep + .25 * clean


@torch.no_grad()
def smoke(fixed, model, side, sample, clean, teacher, logits):
    n = len(sample)
    torch.testing.assert_close(teacher(torch.cat((clean[:n], sample))), torch.cat(tuple(x[:n] for x in logits)),
                               rtol=1.e-5, atol=1.e-5)
    context, action = model.prepare(sample)
    guided, valid = model.restore(context, action)
    unguided, unguided_valid = model.restore(context, action, guided=False)
    native = sample if side == 'lora' else pair(sample)
    restored = model(native)
    if (len(guided) != 2 or not bool(valid & unguided_valid) or restored.shape != native.shape
            or restored.dtype != native.dtype):
        raise ValueError('Unexpected physical stage count or native layout')
    for output, same in zip(guided, unguided, strict=True):
        torch.testing.assert_close(output, same, rtol=0, atol=0)
    torch.testing.assert_close(guided[-1] if side == 'lora' else pair(guided[-1]), restored, rtol=0, atol=0)
    frame = fixed.physical.prepare_coarse(sample)
    direct, _, ok = fixed.physical.solve_prepared(frame, reuse_innovation=True)
    traced, _, trace_ok, trace = fixed.physical.solve_prepared(frame, reuse_innovation=True, return_stages=True)
    if len(trace) != 3 or not bool(ok & trace_ok):
        raise ValueError('The lawful three-stage teacher did not produce a complete trace')
    torch.testing.assert_close(direct, traced, rtol=0, atol=0)
    torch.testing.assert_close(direct, trace[-1], rtol=0, atol=0)
    print('PRACTICAL_TWO_STAGE_NATIVE_SMOKE', side, 'PASS', flush=True)


def fit(rt, side, source, ids, spawn, fixed, model, teacher, *, cached_observations=None):
    device = next(model.parameters()).device
    start = time.monotonic()
    fit_ids, _ = stage.cache.previous.fit_and_used(np.asarray(ids))
    clean, first, clean_logits, raw_logits = stage.cache.load_fit(rt, side, fit_ids, device)
    batch = stage.FIT_BATCH[side]
    smoke(fixed, model, side, first[:batch], clean, teacher, (clean_logits, raw_logits))
    if cached_observations is None:
        packets = route.joint.source_io.packet_arrays(source, fit_ids, side)
        second = stage.pre.partner_observations(packets, fit_ids, side, spawn, practical_partner=stage.risk.PARTNER)
    else:
        cached_first, cached_second = cached_observations
        if (cached_first.dtype != first.dtype or not torch.equal(cached_first.to(device), first)
                or cached_second.dtype != first.dtype or cached_second.shape != first.shape):
            raise ValueError('Cached source observations differ from the native two-stage fit')
        second = cached_second.to(device)
    rendered = time.monotonic()
    count = len(first)
    clean_control = clean[::5]
    context, middle, reference, reference_logits = source_contexts(
        fixed, torch.cat((first, second, clean_control)), model.local_center, teacher, stage.BATCH[side])
    labels = clean_logits.argmax(1)
    confidence = clean_logits.softmax(1).amax(1)
    original = reference_logits[:2*count].unflatten(0, (2, count))
    fails = (original.argmax(-1) != labels[None]).any(0)
    draw = stage.risk.failure_sampler(np.asarray(fails.cpu().tolist(), dtype=bool))
    prepared = time.monotonic()
    params = tuple(p for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=1.e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=.1 * LR)
    rng = np.random.default_rng(SEED)
    for update in range(1, STEPS+1):
        rows = torch.tensor(draw(rng, batch).tolist(), device=device, dtype=torch.long)
        control = 2*count + rows % len(clean_control)
        index = torch.cat((rows, count + rows, control))
        frame = PriorContext(*(x[index] for x in context))
        optimizer.zero_grad(set_to_none=True)
        (intermediate, restored), valid = model.restore(frame, frame.action())
        scores = teacher(restored)
        keep = drift(restored[2*batch:], reference[control]).mean()
        settled = drift(restored[:2*batch], reference[index[:2*batch]]).mean()
        early = drift(intermediate[:2*batch], middle[index[:2*batch]]).mean()
        paired_clean = clean[rows].repeat(2, 1)
        shape = stage.matched.waveform_error(restored[:2*batch], paired_clean).mean()
        identity = source_identity_loss(scores[:2*batch].unflatten(0, (2, batch)), original[:, rows],
            labels[rows], confidence[rows], scores[2*batch:], reference_logits[control])
        objective = .35*early + .50*settled + .10*shape + keep + identity
        if not bool(valid & objective.isfinite()):
            raise FloatingPointError('Invalid two-stage source restoration or objective')
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        if update == 1:
            if not bool(norm > 0.) or any(x.grad is None for x in params):
                raise ValueError('Both priors and the spectral guide must receive gradients')
            print('PRACTICAL_TWO_STAGE_GRADIENT_SMOKE', side, 'PASS', flush=True)
        optimizer.step()
        scheduler.step()
        if update == 1 or update % 100 == 0 or update == STEPS:
            print('PRACTICAL_TWO_STAGE_STEP', side, update, float(objective.detach()), flush=True)
    torch.cuda.synchronize(device)
    model.eval().requires_grad_(False)
    proof = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=rt['code_commit'],
                 source_role='U_s', source_tx_reads=0, source_v_reads=0, target_reads=0,
                 fit_packets=count, fit_cases=list(stage.VIEWS[1:]), seed=SEED, steps=STEPS, batch=batch,
                 backbone_run=route.parent.RUN, backbone_commit=route.PARENT_COMMIT, reference=route.CONTROLS[side],
                 teacher_trace_indices=list(TEACHER_STAGES), student_stages=2, cg_steps=4,
                 parameters=sum(p.numel() for p in model.parameters()), trainable_parameters=sum(p.numel() for p in params),
                 simulator_seconds=rendered-start, teacher_seconds=prepared-rendered,
                 training_seconds=time.monotonic()-prepared, peak_cuda_bytes=torch.cuda.max_memory_allocated())
    folder = Path(rt['run_root']) / side
    with (folder / 'student.pt').open('xb') as stream:
        torch.save(dict(proof=proof, model=model.state_dict()), stream)
    write(folder / 'fit.json', proof)
    print('PRACTICAL_TWO_STAGE_WEIGHTS_FROZEN', side, flush=True)


def worker(runtime, side):
    rt, project, _ = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Expected the registered two-stage GPU')
    numerical_policy()
    torch.manual_seed(SEED)
    source, ids, spawn = route.joint.window_screen.source_with_spawn_path(rt, side)
    teacher = route.joint.source_teacher(rt, side)
    fixed = route.load_model(project, side, torch.device('cuda'))
    anchor = stage.matched.stage.load_anchor(project, side)
    model = NativeTwoStageBridge(fixed, anchor).cuda().eval()
    warm = NativeTwoStageBridge(fixed, anchor).cuda().eval()
    warm.load_state_dict(model.state_dict(), strict=True)
    warm.requires_grad_(False)
    fit(rt, side, source, ids, spawn, fixed, model, teacher)

    def readouts(native):
        raw = complex_iq(native) if native.ndim == 3 else native
        shared = model.prepare(raw)
        first, ok_1 = warm.restore(*shared)
        disabled, ok_2 = model.restore(*shared, guided=False)
        fitted, ok_3 = model.restore(*shared)
        return first[-1], disabled[-1], fitted[-1], ok_1 & ok_2 & ok_3

    stage.predict_v(rt, project, side, fixed, anchor, dict.fromkeys(READOUTS), teacher, modes=MODES,
                    cached_modes=parent.MODES, parent_run=parent.RUN, parent_commit=PARENT_COMMIT,
                    parent_frozen=parent.frozen, native_prediction=readouts)


def frozen(root, side, code):
    proof = read(root / side / 'fit.json')
    expected = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, source_role='U_s', source_tx_reads=0,
                    backbone_run=route.parent.RUN, backbone_commit=route.PARENT_COMMIT, seed=SEED,
                    teacher_trace_indices=list(TEACHER_STAGES), student_stages=2, cg_steps=4,
                    fit_packets=stage.cache.FIT_COUNT)
    if any(proof.get(key) != value for key, value in expected.items()):
        raise ValueError('Incomplete lawful source two-stage fit')
    return stage.matched.frozen(root, side, code, modes=MODES, steps=STEPS, cases=stage.VIEWS, count=stage.COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root / 'state.json')['status'] != f'{STATUS}_FROZEN':
        raise ValueError('Both complete native matrices must be frozen before source truth')
    complete = {side:frozen(root, side, rt['code_commit']) for side in GPUS}
    for side, (ids, rx, days, predictions, errors) in complete.items():
        truth = validation.source_truth(project, side, ids, rx)
        comparisons = {}
        for i, arm in enumerate(READOUTS):
            modes = ('full', 'half_strength_merge', *READOUTS[:i+1])
            idx = [MODES.index(mode) for mode in modes]
            result = summarize(predictions[:, idx], truth, rx, days, modes, draws=2000, seed=stage.matched.SEED)
            comparisons[arm] = dict(scores=result, passes=parent.replication.panel.parent.stage.qualifies(result))
        cases = stage.matched.report_cases(predictions, truth, errors, modes=MODES, cases=stage.VIEWS)
        write(root / side / 'source-scores.json', dict(status=f'{STATUS}_SCORED', dataset=side, truth_last=True,
              target_reads=0, comparisons=comparisons, cases=cases))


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
        scores = {side:read(root / side / 'source-scores.json') for side in GPUS}
        if any(s['status'] != f'{STATUS}_SCORED' or not s['truth_last'] for s in scores.values()):
            raise ValueError('Missing independent two-stage source scores')
    except (OSError, ValueError, subprocess.SubprocessError):
        atomic(root / 'state.json', dict(status=f'{STATUS}_SCORING_FAILED', target_reads=0))
        raise
    passing = {arm:{side:s['comparisons'][arm]['passes'] for side,s in scores.items()} for arm in READOUTS}
    atomic(root / 'state.json', dict(status=f'{STATUS}_SCORED', truth_last=True, target_reads=0, passes=passing))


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
