"""Distill a frozen observer's conditional bias from independent simulated noise."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch

from experiments.cric_dura_comparison.io import tensor, write

from .full_packet_views import source_role
from .w24_observation_anchor_run import (
    BATCH, DEVICE, DURA_RUN, EDGE, FIRST_NOISY_UPDATE, SEED, SOURCE, TRAIN_NAMESPACE, VIEWS,
    WIENER_COMPLEX_RUN, WIENER_DEBIAS_RUN, as_iq, bind_redraw_simulator, calibration_rows, components, debias_parent,
    dura_model, shape_parent, source_contract, source_tools, trace_components, training_panel, update_budget, variants,
)
from .w24_observation_residual import (
    WienerComplexRefinement, WienerShapeRefinement, capture_scale, chirp_shape, keep_low_noise, observation_context,
    offband_power,
)


TEACHER_PAIRS = 2
HOLDOUT_PER_RX = 20
PANEL_SEED = SEED + 18
SHAPE_PANEL_SEED = SEED + 33
NOISE_RESPONSE_WEIGHT = .25


def independent_panels(rx, *, shape=False):
    previous = training_panel(rx, expanded=True)
    calibration = calibration_rows(rx, previous)
    available = np.ones(len(rx), dtype=bool)
    available[previous.ravel()] = False
    available[calibration] = False
    if shape:
        debias_fit, debias_holdout, _ = independent_panels(rx)
        available[debias_fit.ravel()] = False
        available[debias_holdout] = False
    per_receiver = previous.size // len(SOURCE)
    rng = np.random.default_rng(SHAPE_PANEL_SEED if shape else PANEL_SEED)
    rows = np.stack([rng.choice(np.flatnonzero((rx == name) & available), per_receiver + HOLDOUT_PER_RX,
                               replace=False) for name in SOURCE])
    fit = rows[:, :per_receiver].reshape(len(SOURCE), len(VIEWS), -1).transpose(1, 0, 2)
    return fit.reshape(len(VIEWS), -1), rows[:, per_receiver:].ravel(), len(calibration)


def antithetic_views(reference, positives):
    for view in positives:
        yield view
        yield (2 * reference - view).astype(view.dtype, copy=False)


def paired_views(scene, item, *, student_pair=False):
    identity, receiver, clean = item
    if scene == 'clean':
        return (clean,) * (3 if student_pair else 2)
    primary, reference, _, *other = trace_components(clean, scene, receiver, identity, TRAIN_NAMESPACE,
                                                     redraw=TEACHER_PAIRS)
    views = (primary, reference.astype(np.complex64), *antithetic_views(reference, other))
    if student_pair:
        views += ((2 * reference - primary).astype(primary.dtype),)
    return views


@torch.no_grad()
def terms(head, dura, threshold, raw, reference, *teacher_views):
    scale, observed, *_, predicted = observation_context(dura, raw)
    removed, log_variance = head.parent_terms(observed, predicted)
    teacher_outputs = []
    for view in teacher_views:
        teacher_scale, y, *_, estimate = observation_context(dura, view)
        recovered = (y - head.parent(y, estimate)) * teacher_scale
        teacher_outputs.append(keep_low_noise(view, recovered, offband_power(y) > threshold))
    expected = torch.stack(teacher_outputs).mean(0) if teacher_outputs else reference
    # All teacher outputs are averaged in physical units before using the primary scale.
    return (observed, predicted, removed, log_variance), (expected - reference) / scale, (raw - reference) / scale


def bias_risk(frontend, delta, bias):
    error = delta - bias
    native = error.abs().square().mean(-1) / (bias.abs().square().mean(-1) + 1e-4)
    aperture = tuple(frontend.aperture(x)[..., :-2 * EDGE] for x in (error, bias))
    center_error, center_bias = (x.abs().square().mean(dim=(-2, -1)) for x in aperture)
    return (native + 2 * center_error / (center_bias + 1e-5)).mean()


@torch.no_grad()
def shape_terms(head, dura, threshold, primary, reference, *views):
    *teacher, opposite = views
    before, bias, _ = terms(head, dura, threshold, primary, reference, *teacher)
    after, _, _ = terms(head, dura, threshold, opposite, reference)
    primary_scale = capture_scale(primary)
    ratio = capture_scale(opposite) / primary_scale
    signal = reference / primary_scale
    restored = tuple(keep_low_noise(x[0], x[0] - x[2], offband_power(x[0]) > threshold)
                     for x in (before, after))
    half_response = .5 * (restored[0] - restored[1] * ratio)
    return (*before, *after, ratio, chirp_shape(bias, signal), chirp_shape(half_response, signal))


def shape_risk(frontend, first, second, ratio, shape_bias, shape_response, *, stable=False):
    aligned = second * ratio
    if stable:
        return .5 * (bias_risk(frontend, first, shape_bias) + bias_risk(frontend, aligned, shape_bias))
    correction_bias = .5 * (first + aligned)
    correction_response = .5 * (first - aligned)
    return (bias_risk(frontend, correction_bias, shape_bias)
            + NOISE_RESPONSE_WEIGHT * bias_risk(frontend, correction_response, shape_response))


def batches(data, ids, rx, rows, scene, pool, *, student_pair=False):
    jobs = ((ids[i], rx[i], data[i]) for i in rows)
    views = list(pool.map(partial(paired_views, scene, student_pair=student_pair), jobs))
    for start in range(0, len(views), BATCH):
        yield tuple(as_iq(np.stack(x)) for x in zip(*views[start:start + BATCH], strict=True))


@torch.no_grad()
def holdout_moments(head, dura, threshold, frontend, features, *, student_pair=False):
    records = []
    for raw, reference, *redraws in features:
        if student_pair:
            *redraws, opposite = redraws
        inputs, bias, exact_noise = terms(head, dura, threshold, raw, reference, *redraws)
        delta = head.removed_delta(*inputs)
        active = offband_power(inputs[0]) > threshold
        base = keep_low_noise(torch.zeros_like(inputs[2]), inputs[2], active)
        fitted = keep_low_noise(base, inputs[2] + delta, active)
        errors = (bias, bias - (fitted - base), exact_noise - base, exact_noise - fitted)
        if student_pair:
            primary_scale = capture_scale(raw)
            signal = reference / primary_scale
            other, _, _ = terms(head, dura, threshold, opposite, reference)
            other_delta = head.removed_delta(*other)
            other_active = offband_power(other[0]) > threshold
            other_base = keep_low_noise(torch.zeros_like(other[2]), other[2], other_active)
            other_fit = keep_low_noise(other_base, other[2] + other_delta, other_active)
            ratio = capture_scale(opposite) / primary_scale
            parent_response = .5 * ((inputs[0] - base) - ratio * (other[0] - other_base))
            final_response = .5 * ((inputs[0] - fitted) - ratio * (other[0] - other_fit))
            errors += tuple(chirp_shape(x, signal) for x in (*errors[:2], parent_response, final_response))
        visible = torch.stack([frontend.aperture(x)[..., :-2 * EDGE].abs().square().mean((-2, -1))
                               for x in errors], dim=-1)
        records.extend(visible.tolist())
    matrix = np.asarray(records)
    if not np.isfinite(matrix).all():
        raise ValueError('Source U holdout bias statistics must be finite')
    return dict(n=len(matrix), mean_center_power=matrix.mean(0).tolist(),
                median_center_power=np.median(matrix, axis=0).tolist())


def fit_debias(rt):
    root, source = (Path(rt[k]) for k in ('run_root', 'source_root'))
    contract = source_contract(source)
    data, rx, ids, _ = source_role(source, contract, 'U_s')
    shape = rt.get('wiener_shape', False)
    stable = rt.get('shape_stable', False)
    parent, threshold = (shape_parent if shape else debias_parent)(rt, contract)
    if not 0 < threshold < 1:
        raise ValueError('The frozen parent source gate is invalid')
    torch.manual_seed(SEED)
    head = (WienerShapeRefinement if shape else WienerComplexRefinement)(parent).to(DEVICE)
    dura = dura_model(Path(rt['dura_parent']), contract, DEVICE).eval().requires_grad_(False)
    frontend, _ = source_tools(rt, DEVICE)
    frontend.requires_grad_(False)

    fit_panel, holdout, cal_count = independent_panels(rx, shape=shape)
    i = fit_panel[-1, 0]
    row = (ids[i], rx[i], data[i])
    scene = VIEWS[-1]
    original, quiet = components(TRAIN_NAMESPACE, scene, row)
    bind_redraw_simulator(rt['release_root'])
    pair = paired_views(scene, row, student_pair=shape)
    if not (np.array_equal(pair[0], original) and np.array_equal(pair[1], quiet)
            and len(pair) == 2 + 2 * TEACHER_PAIRS + int(shape) and not np.array_equal(pair[0], pair[2])
            and np.allclose((pair[2] + pair[3]) * .5, quiet, rtol=2e-6, atol=5e-7)):
        raise ValueError('Teacher draws must preserve signal, keep the primary and cancel paired noise')
    if shape and not np.allclose((pair[0] + pair[-1]) * .5, quiet, rtol=2e-6, atol=5e-7):
        raise ValueError('The student counter-observation must reverse only the primary additive noise')
    with torch.no_grad():
        views = tuple(as_iq(x[None]) for x in pair)
        if shape:
            terms_pair = shape_terms(head, dura, threshold, *views)
            initial = head.removed_delta(*terms_pair[:4])
            opposite = head.removed_delta(*terms_pair[4:8])
            risks = shape_risk(frontend, initial, opposite, *terms_pair[8:], stable=stable)
        else:
            inputs, bias, _ = terms(head, dura, threshold, *views)
            initial = head.removed_delta(*inputs)
            risks = bias_risk(frontend, initial, bias)
        outcomes, _ = variants(views[0], head, dura, threshold, phase_anchor=True)
        if (torch.count_nonzero(initial) or not risks.isfinite() or not risks > 0
                or any(x.shape != views[0].shape or not x.isfinite().all() for x in outcomes)):
            raise ValueError('Real source smoke did not reproduce the parent or a finite nonzero teacher bias')
    write(root / 'smoke.json', dict(status='PASS', source_role='U_s', zero_refinement_parity=True,
                                    independent_pairs=TEACHER_PAIRS, target_reads=0))
    print('OBSERVATION_BIAS_SMOKE PASS', flush=True)

    cached = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for scene, rows in zip(VIEWS, fit_panel, strict=True):
            for raw, reference, *redraws in batches(data, ids, rx, rows, scene, pool, student_pair=shape):
                if shape:
                    cached.append(shape_terms(head, dura, threshold, raw, reference, *redraws))
                else:
                    inputs, bias, _ = terms(head, dura, threshold, raw, reference, *redraws)
                    cached.append((*inputs, bias))
            print('OBSERVATION_BIAS_CACHE', scene, len(rows), flush=True)
    values = tuple(torch.cat(column) for column in zip(*cached, strict=True))
    del cached
    steps = update_budget(rt)
    width = fit_panel.shape[1]
    rng = np.random.default_rng((SHAPE_PANEL_SEED if shape else PANEL_SEED) + 1)
    optimizer = torch.optim.AdamW(head.refinement.parameters(), lr=3e-4, weight_decay=1e-4)
    for step in range(1, steps + 1):
        scene = (step - 1) % len(VIEWS)
        indices = tensor(rng.choice(width, BATCH, replace=False).astype(np.int64) + width * scene, DEVICE)
        packet = tuple(value[indices] for value in values)
        if shape:
            first = head.removed_delta(*packet[:4])
            second = head.removed_delta(*packet[4:8])
            loss = shape_risk(frontend, first, second, *packet[8:], stable=stable)
        else:
            loss = bias_risk(frontend, head.removed_delta(*packet[:-1]), packet[-1])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(head.refinement.parameters(), 1., error_if_nonfinite=True)
        if step == FIRST_NOISY_UPDATE and not grad > 0:
            raise ValueError('Teacher bias must induce a nonzero first noisy update')
        optimizer.step()
        if step <= FIRST_NOISY_UPDATE or step % 320 == 0:
            print('OBSERVATION_BIAS_UPDATE', step, float(loss.detach()), flush=True)

    del values
    with (root / 'observation-anchor.pt').open('xb') as stream:
        torch.save(head.refinement.state_dict(), stream)
    with ThreadPoolExecutor(max_workers=6) as pool:
        metrics = {scene: holdout_moments(head, dura, threshold, frontend,
                   batches(data, ids, rx, holdout, scene, pool, student_pair=shape),
                   student_pair=shape) for scene in (VIEWS[0], VIEWS[1], VIEWS[-1])}
    columns = ['parent_teacher_bias_power', 'corrected_teacher_bias_power', 'parent_error_power', 'corrected_error_power']
    if shape:
        columns.extend(['parent_shape_bias_power', 'corrected_shape_bias_power',
                        'parent_shape_response_power', 'corrected_shape_response_power'])
    write(root / 'source-u-holdout.json', dict(source_role='U_s', target_reads=0, by_scene=metrics, metrics=columns))
    write(root / 'fit.json', dict(status='SOURCE_FROZEN', seed=SEED, steps=steps, threshold=threshold,
          source_role='U_s', physical_packets=int(fit_panel.size), clean_calibration=cal_count,
          calibration_reused=True, heldout_packets=len(holdout), independent_teacher_pairs=TEACHER_PAIRS,
          parameters=sum(p.numel() for p in head.parameters()),
          trainable_parameters=sum(p.numel() for p in head.refinement.parameters()),
          target_reads=0, F_reads=0, TX_reads=0, V_reads=0,
          source_contract=contract['protocol'], parent=DURA_RUN, paired_identity=True, peer_reference=True,
          expanded_peer=True, noise_redraw=True, center_phase=True, wiener_debias=not shape,
          debias_parent=None if shape else WIENER_COMPLEX_RUN, wiener_shape=shape,
          shape_parent=WIENER_DEBIAS_RUN if shape else None, shape_stable=stable,
          noise_response_weight=NOISE_RESPONSE_WEIGHT if shape and not stable else 0.))
