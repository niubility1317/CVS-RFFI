"""Matched Practical source training of ordinary and preservation-projected native stages."""

import argparse
import copy
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import NamedTuple

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.pamf_lora_main import unified_context_exchange_source as previous
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_lora_main.unified_practical_stage_tuning import (
    LowUrbanGuard, PracticalStageTunedRecovery, combine_gradients, repair_and_keep,
)
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261202-phase1-unified-practical-stage-tuning-source-s2026122071-r01'
MODULE = 'experiments.pamf_lora_main.unified_stage_tuning_source'
STATUS = 'SOURCE_PRACTICAL_STAGE_TUNING'
PREVIOUS_COMMIT = 'e349a8a5e1851a811fbce8425f84040337f42523'
SEED, STEPS, LR = 2026122071, 360, .00012
GPUS, BATCH, VIEWS, COUNT = previous.GPUS, previous.BATCH, previous.VIEWS, previous.COUNT
FIT_BATCH = {'lora': 4, 'wisig': 16}
MODES = ('direct', 'full', 'ordinary', 'projected')
read, write, matched, route = previous.read, previous.write, previous.matched, previous.route
pre, cache, risk = matched.pre, matched.cache, previous.previous.risk


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project/'runs'/RUN:
        raise ValueError('Expected the immutable Practical stage tuning run')
    return rt, project, root


def train(stages, loss_at, draw, *, side, arm, device):
    params = tuple(stages.parameters())
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=1.e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=.1 * LR)
    rng = np.random.default_rng(SEED)
    conflicts = torch.zeros((), device=device, dtype=torch.long)
    for step in range(1, STEPS + 1):
        rows = torch.tensor(draw(rng, FIT_BATCH[side]).tolist(), device=device, dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        repair, keep = loss_at(rows)
        if not bool(repair.isfinite() & keep.isfinite()):
            raise FloatingPointError('Invalid paired stage tuning objective')
        if arm == 'ordinary':
            (repair + keep).backward()
        else:
            repair_grad = torch.autograd.grad(repair, params, retain_graph=True)
            keep_grad = torch.autograd.grad(keep, params)
            update, conflict = combine_gradients(repair_grad, keep_grad)
            for parameter, gradient in zip(params, update, strict=True):
                parameter.grad = gradient
            conflicts += conflict
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        if step == 1:
            if not bool(norm > 0.) or any(parameter.grad is None for parameter in params):
                raise ValueError('Every selected stage requires a real source gradient')
            print('UNIFIED_ROUTED_REAL_SOURCE_SMOKE', side, arm, 'PASS', flush=True)
        optimizer.step()
        schedule.step()
        if step == 1 or step % 100 == 0 or step == STEPS:
            print('UNIFIED_ROUTED_SOURCE_STEP', side, arm, step, float(repair.detach()), float(keep.detach()), flush=True)
    torch.cuda.synchronize(device)
    return int(conflicts)


class FitInputs(NamedTuple):
    first: torch.Tensor
    second: torch.Tensor
    control: torch.Tensor
    fixed_iq: torch.Tensor
    fixed_logits: torch.Tensor
    fixed_clean: torch.Tensor
    labels: torch.Tensor
    confidence: torch.Tensor
    low: torch.Tensor
    preparation_seconds: float
    reference_seconds: float


def prepare_fit(rt, side, source, ids, spawn, fixed, anchor, teacher):
    start = time.monotonic()
    device = next(fixed.parameters()).device
    fit_ids, _ = cache.previous.fit_and_used(np.asarray(ids))
    clean, first, clean_logits, raw_logits = cache.load_fit(rt, side, fit_ids, device)
    batch = BATCH[side]
    with torch.no_grad():
        raw = first[:batch]
        native = raw if side == 'lora' else pair(raw)
        reference = pre.branch_waveform(fixed, raw, anchor)
        initial = PracticalStageTunedRecovery(fixed, anchor).eval()
        torch.testing.assert_close(initial(native), reference if side == 'lora' else pair(reference), rtol=0, atol=0)
        actual = teacher(torch.cat((clean[:batch], raw)))
        torch.testing.assert_close(actual, torch.cat((clean_logits[:batch], raw_logits[:batch])), rtol=1.e-5, atol=1.e-5)
    print('PRACTICAL_STAGE_TUNING_NATIVE_SMOKE', side, 'PASS', flush=True)

    packets = route.joint.source_io.packet_arrays(source, fit_ids, side)
    second = pre.partner_observations(packets, fit_ids, side, spawn, practical_partner=risk.PARTNER)
    rendered = time.monotonic()
    control = clean[::5]
    fixed_iq, fixed_logits = pre.reference_views(fixed, teacher, first, second, anchor, batch)
    with torch.no_grad():
        fixed_clean = torch.cat([pre.branch_waveform(fixed, x, anchor) for x in control.split(batch)])
    labels = clean_logits.argmax(1)
    confidence = clean_logits.softmax(1).amax(1)
    low = risk.low_urban_mask(len(fit_ids), device)
    return FitInputs(first, second, control, fixed_iq, fixed_logits, fixed_clean, labels, confidence, low,
                     rendered-start, time.monotonic()-rendered)


def fit(rt, side, source, ids, spawn, fixed, anchor, teacher, *, arms=MODES[2:],
        objective=repair_and_keep, status=STATUS, use_guard=False, prepared=None):
    if prepared is None:
        prepared = prepare_fit(rt, side, source, ids, spawn, fixed, anchor, teacher)
    first, second, control, fixed_iq, fixed_logits, fixed_clean, labels, confidence, low = prepared[:9]
    device = first.device
    models = {arm:PracticalStageTunedRecovery(copy.deepcopy(fixed), anchor).eval() for arm in arms}
    failed = (fixed_logits.argmax(-1) != labels[None]).any(0)
    draw = risk.failure_sampler(np.asarray(failed.cpu().tolist(), dtype=bool))

    states, durations, conflicts = {}, {}, {}
    for arm, model in models.items():
        stages = model.trainable_stages()
        guard = LowUrbanGuard(first, second, fixed_iq, fixed_logits, labels, confidence, low, seed=SEED+1) if use_guard else None

        def loss(indices):
            panel = indices % len(control)
            packets = (first[indices], second[indices], control[panel])
            if guard is not None:
                guard_iq, guard_reference, guard_label, guard_margin = guard.draw()
                packets = (*packets, guard_iq)
            raw = torch.cat(packets)
            result, valid = model.selected(raw)
            if not bool(valid):
                raise FloatingPointError('Invalid tuned native recovery while fitting')
            n = len(indices)
            a, b, kept = result[:3*n].chunk(3)
            guard_out = result[3*n:]
            recognition = teacher(torch.cat((a, b, guard_out)))
            scores = recognition[:2*n].unflatten(0, (2, n))
            repair, keep = objective(scores, fixed_logits[:, indices], labels[indices], confidence[indices],
                                     low[:, indices], torch.stack((a, b)), fixed_iq[:, indices], kept, fixed_clean[panel])
            if guard is not None:
                keep = keep + .5 * guard.loss(guard_out, recognition[2*n:], guard_reference, guard_label, guard_margin)
            return repair, keep

        train_started = time.monotonic()
        conflicts[arm] = train(stages, loss, draw, side=side, arm=arm, device=device)
        durations[arm] = time.monotonic() - train_started
        states[arm] = stages.state_dict()
        model.eval().requires_grad_(False)
    proof = dict(status=f'{status}_WEIGHTS_FROZEN', dataset=side, code_commit=rt['code_commit'],
                 source_role='U_s', fit_cases=list(VIEWS[1:]), fit_packets=len(first),
                 steps=STEPS, seed=SEED, batch=FIT_BATCH[side], matched_arms=list(arms),
                 low_urban_views=int(low.sum()), source_tx_reads=0, source_v_reads=0, target_reads=0,
                 reference=route.CONTROLS[side], parameters=sum(p.numel() for p in stages.parameters()),
                 conflicts=conflicts['projected'], preparation_seconds=prepared.preparation_seconds,
                 reference_seconds=prepared.reference_seconds, fit_seconds=durations,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated())
    if use_guard:
        proof.update(guard_groups=len(guard.pools), guard_eligible=guard.counts,
                     guard_pool=[len(pool) for pool in guard.pools], guard_seed=SEED+1)
    folder = Path(rt['run_root'])/side
    with (folder/'heads.pt').open('xb') as stream:
        torch.save(dict(proof=proof, weights=states), stream)
    write(folder/'fit.json', proof)
    return models


@torch.no_grad()
def predict_v(rt, project, side, fixed, anchor, models, teacher, *, modes=MODES, cached_modes=MODES[:2],
              parent_run=previous.RUN, parent_commit=PREVIOUS_COMMIT, parent_frozen=previous.frozen,
              native_prediction=None):
    if modes[:len(cached_modes)] != cached_modes or len(modes) != len(cached_modes) + len(models):
        raise ValueError('Expected the registered new readouts and preceding cached controls')
    earlier = project/'runs'/parent_run
    original = parent_frozen(earlier, side, parent_commit)
    ids, rx, days, original_pred, original_error = original
    observations = matched.provenance.source_observations(project, side, original)

    def load(view):
        native = matched.provenance.native_tensor(matched.validation.load_array(observations, view)).cuda()
        validate_native_iq(native)
        if len(native) != len(ids):
            raise ValueError('Wrong source V native IQ count')
        return native

    def predict(native):
        raw = complex_iq(native) if native.ndim == 3 else native
        results, valid = zip(*(model.selected(raw) for model in models.values()), strict=True)
        return (*results, torch.stack(valid).all())

    start_time = time.monotonic()
    graph = GraphCache(predict if native_prediction is None else native_prediction, validator=validate_native_iq)
    clean = load('clean')
    if clean.ndim == 3:
        clean = complex_iq(clean)
    decisions, distances = [], []
    for i, view in enumerate(VIEWS):
        values = load(view)
        predicted, errors = [], []
        for start in range(0, len(values), BATCH[side]):
            native = values[start:start+BATCH[side]]
            *waves, valid = graph(native)
            if not bool(valid):
                raise FloatingPointError('Failure in frozen stage-tuned native solver')
            if start == 0:
                raw = complex_iq(native) if native.ndim == 3 else native
                reference = pre.branch_waveform(fixed, raw, anchor)
                logits = teacher(torch.cat((reference, *waves)))
                control, logits = logits[:len(native)], logits[len(native):]
                actual = np.asarray(control.argmax(1).cpu().tolist(), dtype=np.int16)
                if not bool(control.isfinite().all()) or not np.array_equal(actual, original_pred[i, 1, :len(native)]):
                    raise ValueError('Tuned-stage reference disagrees with frozen source control')
            else:
                logits = teacher(torch.cat(waves))
            if (logits.shape != (len(models)*len(native), matched.validation.CLASSES_PER_SIDE[side])
                    or not bool(logits.isfinite().all())):
                raise ValueError('Invalid frozen-stage recognition')
            predicted.append(np.asarray(logits.argmax(1).reshape(len(models), len(native)).cpu().tolist(), dtype=np.int16))
            ref = clean[start:start+len(native)]
            errors.append(np.asarray(torch.stack([matched.waveform_error(w, ref) for w in waves]).cpu().tolist(),
                                     dtype=np.float32))
        decisions.append(np.concatenate(predicted, axis=1))
        distances.append(np.concatenate(errors, axis=1))
        print('CHANNEL_STRUCTURE_SOURCE_CASE', side, view, len(ids), flush=True)
    folder = Path(rt['run_root'])/side
    cached = slice(None, len(cached_modes))
    with (folder/'source-predictions.npz').open('xb') as stream:
        np.savez(stream, ids=ids, rx=rx, days=days,
                 predictions=np.concatenate((original_pred[:, cached], np.stack(decisions)), 1),
                 waveform=np.concatenate((original_error[:, cached], np.stack(distances)), 1))
    write(folder/'predictions-frozen.json', dict(status='SOURCE_CHANNEL_STRUCTURE_PREDICTIONS_FROZEN',
          dataset=side, count=len(ids), source_role='V', cases=list(VIEWS), modes=list(modes),
          code_commit=rt['code_commit'], source_truth_reads=0, target_reads=0, reused=list(cached_modes),
          reference_run=parent_run, source_prediction_seconds=time.monotonic()-start_time))


def worker(runtime, side):
    rt, project, _ = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected physical GPU for Practical stage tuning')
    numerical_policy()
    torch.manual_seed(SEED)
    source, ids, spawn = route.joint.window_screen.source_with_spawn_path(rt, side)
    teacher = route.joint.source_teacher(rt, side)
    fixed = route.load_model(project, side, torch.device('cuda'))
    anchor = matched.stage.load_anchor(project, side)
    models = fit(rt, side, source, ids, spawn, fixed, anchor, teacher)
    predict_v(rt, project, side, fixed, anchor, models, teacher)


def frozen(root, side, code):
    fit = read(root/side/'fit.json')
    expected = dict(status=f'{STATUS}_WEIGHTS_FROZEN', fit_cases=list(VIEWS[1:]), fit_packets=cache.FIT_COUNT,
                    low_urban_views=cache.FIT_COUNT, source_tx_reads=0, seed=SEED, matched_arms=list(MODES[2:]))
    if any(fit.get(key) != value for key, value in expected.items()):
        raise ValueError('Missing the complete matched native stage fit')
    return matched.frozen(root, side, code, modes=MODES, steps=STEPS, cases=VIEWS, count=COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root/'state.json')['status'] != f'{STATUS}_FROZEN':
        raise ValueError('Expected independent CPU truth after both fits and complete predictions')
    complete = {side:frozen(root, side, rt['code_commit']) for side in GPUS}
    for side, (ids, rx, days, prediction, errors) in complete.items():
        truth = matched.validation.source_truth(project, side, ids, rx)
        metrics = summarize(prediction, truth, rx, days, MODES, draws=2000, seed=matched.SEED)
        ordinary = summarize(prediction[:, 1:3], truth, rx, days, MODES[1:3], draws=2000, seed=matched.SEED)
        cases = matched.report_cases(prediction, truth, errors, modes=MODES, cases=VIEWS)
        write(root/side/'source-scores.json', dict(status=f'{STATUS}_SCORED', dataset=side, truth_last=True,
              target_reads=0, practical=metrics, ordinary_vs_full=ordinary, cases=cases))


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
            s = read(root/side/'source-scores.json')
            if s['status'] != f'{STATUS}_SCORED' or not s['truth_last']:
                raise ValueError('Incomplete independent stage tuning score')
    except (OSError, ValueError, subprocess.SubprocessError):
        atomic(root/'state.json', dict(status=f'{STATUS}_SCORING_FAILED', target_reads=0))
        raise
    atomic(root/'state.json', dict(status=f'{STATUS}_SCORED', truth_last=True, target_reads=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker', 'score'):
        entry = actions.add_parser(name)
        entry.add_argument('runtime', type=Path)
        if name == 'worker':
            entry.add_argument('side', choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch':dispatch, 'worker':worker, 'score':score}[args.pop('action')](**args)
