"""Supervise the feasible per-observation edit against exact simulated IQ."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import tensor, write

from .full_packet_views import source_role
from .w24_observation_anchor_run import (
    BATCH, DEVICE, DURA_RUN, EDGE, FIRST_NOISY_UPDATE, SEED, SOURCE, TRAIN_NAMESPACE, VIEWS,
    WIENER_EXACT_PEER_RUN, WIENER_SHAPE_RUN, as_iq, calibration_rows, components, direction_backbone, dura_model, exact_shape_parent,
    source_contract, source_tools, training_panel, update_budget, variants,
)
from .w24_observation_debias_fit import HOLDOUT_PER_RX, bias_risk, independent_panels
from .w24_observation_residual import (
    CHIRP_POINTS, WienerDirectionCalibratedRefinement, WienerPeerShapeRefinement, WienerShapeRefinement,
    chirp_shape, keep_low_noise, observation_context, offband_power,
)


PANEL_SEED = SEED + 46
DIRECTION_PANEL_SEED = SEED + 57
PER_RX_VIEW = 96
METRICS = ('parent_feasible_error_power', 'corrected_feasible_error_power',
           'parent_center_error_power', 'corrected_center_error_power', 'oracle_center_error_power')


def exact_panels(rx, *, calibrated=False):
    old_fit = training_panel(rx, expanded=True)
    calibration = calibration_rows(rx, old_fit)
    available = np.ones(len(rx), dtype=bool)
    available[old_fit.ravel()] = False
    available[calibration] = False
    for shape in (False, True):
        fit, holdout, _ = independent_panels(rx, shape=shape)
        available[fit.ravel()] = False
        available[holdout] = False
    if calibrated:
        fit, holdout, _ = exact_panels(rx)
        available[fit.ravel()] = False
        available[holdout] = False
    rng = np.random.default_rng(DIRECTION_PANEL_SEED if calibrated else PANEL_SEED)
    count = len(VIEWS) * PER_RX_VIEW
    rows = np.stack([rng.choice(np.flatnonzero((rx == name) & available), count + HOLDOUT_PER_RX,
                               replace=False) for name in SOURCE])
    fit = rows[:, :count].reshape(len(SOURCE), len(VIEWS), PER_RX_VIEW).transpose(1, 0, 2)
    return fit.reshape(len(VIEWS), -1), rows[:, count:].ravel(), len(calibration)


def exact_views(scene, item):
    observed, reference = components(TRAIN_NAMESPACE, scene, item)
    opposite = reference + (reference - observed)
    return observed, opposite, reference


def batch_views(data, ids, rx, rows, scene, pool):
    jobs = ((ids[i], rx[i], data[i]) for i in rows)
    stream = pool.map(partial(exact_views, scene), jobs)
    for start in range(0, len(rows), BATCH):
        packets = [next(stream) for _ in range(min(BATCH, len(rows) - start))]
        yield tuple(as_iq(np.stack(chunk)) for chunk in zip(*packets, strict=True))


@torch.no_grad()
def exact_terms(head, dura, raw, reference):
    scale, y, *_, predicted = observation_context(dura, raw)
    removed, log_variance = head.parent_terms(y, predicted)
    parent = y - removed
    error = parent - reference / scale
    target = chirp_shape(error, parent)
    return (y, predicted, removed, log_variance), target, error


def signed_direction_risk(estimate, target):
    cross = (estimate.conj() * target).real.sum(-1)
    target_norm = torch.linalg.vector_norm(target, dim=-1)
    estimate_norm = torch.linalg.vector_norm(estimate, dim=-1)
    cosine = (cross / (estimate_norm * target_norm).clamp_min(1e-8)).clamp(-1, 1)
    return ((1 - cosine) * target_norm).sum() / target_norm.sum().clamp_min(1e-8)


def gain_risk(direction, target, gain):
    edit = direction.detach()
    power = edit.abs().square().mean(-1)
    optimal = (edit.conj() * target).real.mean(-1) / power.clamp_min(1e-12)
    error = F.smooth_l1_loss(gain.squeeze(-1), optimal.clamp(0, 2), beta=.25, reduction='none')
    return (power * error).sum() / power.sum().clamp_min(1e-12)


def calibrated_risk(frontend, direction, target, gain):
    native = tuple(x.unflatten(-1, (8, CHIRP_POINTS)) for x in (direction, target))
    center = tuple(frontend.aperture(x)[..., :-2 * EDGE] for x in (direction, target))
    return (.4 * signed_direction_risk(*native) + .6 * signed_direction_risk(*center)
            + .15 * bias_risk(frontend, direction, target) + .35 * gain_risk(*native, gain))


@torch.no_grad()
def heldout_summary(head, dura, threshold, frontend, observations, *, track_direction=False):
    moments = []
    directional = []
    for raw, _, reference in observations:
        inputs, target, error = exact_terms(head, dura, raw, reference)
        active = offband_power(inputs[0]) > threshold
        delta = head.removed_delta(*inputs)
        delta = keep_low_noise(torch.zeros_like(delta), delta, active)
        parent_error = keep_low_noise(error + inputs[2], error, active)
        oracle_error = parent_error - keep_low_noise(torch.zeros_like(target), target, active)
        feasible = keep_low_noise(torch.zeros_like(target), target, active)
        errors = (feasible, feasible - delta, parent_error, parent_error - delta, oracle_error)
        center = [frontend.aperture(x)[..., :-2 * EDGE].abs().square().mean(dim=(-2, -1)) for x in errors]
        moments.extend(torch.stack(center, dim=-1).tolist())
        if track_direction:
            edit, exact = (x.unflatten(-1, (8, CHIRP_POINTS))[active] for x in (delta, target))
            power = exact.abs().square().sum(-1)
            cross = (edit.conj() * exact).real.sum(-1)
            positive = cross.clamp_min(0).square() / power.clamp_min(1e-12)
            transverse = edit - exact * (cross / power.clamp_min(1e-12))[..., None]
            directional.append(torch.stack((edit.abs().square().sum(), positive.sum(),
                                            transverse.abs().square().sum())).tolist())
    values = np.asarray(moments)
    if not np.isfinite(values).all():
        raise ValueError('Exact-shape holdout metrics must be finite')
    result = dict(n=len(values), mean_center_power=values.mean(0).tolist(),
                  median_center_power=np.median(values, axis=0).tolist())
    if track_direction:
        total, positive, transverse = np.sum(directional, axis=0)
        result.update(native_edit_energy=float(total), native_forward_fraction=float(positive / total) if total else None,
                      native_transverse_fraction=float(transverse / total) if total else None)
    return result


def fit_exact_shape(rt):
    root, source = (Path(rt[key]) for key in ('run_root', 'source_root'))
    contract = source_contract(source)
    data, rx, ids, _ = source_role(source, contract, 'U_s')
    calibrated = rt.get('direction_calibrated', False)
    parent, threshold = (direction_backbone if calibrated else exact_shape_parent)(rt, contract)
    if not 0 < threshold < 1:
        raise ValueError('The frozen parent source gate is invalid')
    peer = rt.get('exact_peer', False)
    torch.manual_seed(SEED)
    constructor = WienerDirectionCalibratedRefinement if calibrated else (
        WienerPeerShapeRefinement if peer else WienerShapeRefinement
    )
    head = constructor(parent).to(DEVICE)
    dura = dura_model(Path(rt['dura_parent']), contract, DEVICE).eval().requires_grad_(False)
    frontend, _ = source_tools(rt, DEVICE)
    frontend.requires_grad_(False)

    panels, holdout, cal_count = exact_panels(rx, calibrated=calibrated)
    i = panels[-1, 0]
    probe = exact_views(VIEWS[-1], (ids[i], rx[i], data[i]))
    raw, opposite, reference = (as_iq(x[None]) for x in probe)
    if not torch.allclose((raw + opposite) * .5, reference, rtol=2e-6, atol=5e-7):
        raise ValueError('Synthetic opposite must reverse only the injected additive noise')
    with torch.no_grad():
        inputs, target, error = exact_terms(head, dura, raw, reference)
        edit = head.removed_delta(*inputs)
        results, _ = variants(raw, head, dura, threshold, phase_anchor=True)
        value = bias_risk(frontend, edit, target)
        initial = parent.removed_delta(*inputs) if calibrated else torch.zeros_like(edit)
        if (not torch.equal(edit, initial) or not value.isfinite() or not value > 0
                or not (error - target).abs().square().sum() < error.abs().square().sum()
                or any(x.shape != raw.shape or not x.isfinite().all() for x in results)):
            raise ValueError('Real U smoke must preserve the initial parent and have a feasible nonzero correction')
    parity = {'r35_initial_parity': True} if calibrated else {'zero_refinement_parity': True}
    write(root / 'smoke.json', dict(status='PASS', source_role='U_s', target_reads=0, exact_peer=peer, **parity))
    print('OBSERVATION_EXACT_SHAPE_SMOKE PASS', flush=True)

    cached = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for scene, rows in zip(VIEWS, panels, strict=True):
            for raw, opposite, reference in batch_views(data, ids, rx, rows, scene, pool):
                for observation in (raw, opposite):
                    inputs, target, _ = exact_terms(head, dura, observation, reference)
                    cached.append((*inputs, target))
            print('OBSERVATION_EXACT_SHAPE_CACHE', scene, len(rows), flush=True)
    values = tuple(torch.cat(column) for column in zip(*cached, strict=True))
    del cached
    steps = update_budget(rt)
    width = panels.shape[1] * 2
    rng = np.random.default_rng((DIRECTION_PANEL_SEED if calibrated else PANEL_SEED) + 1)
    optimizer = torch.optim.AdamW(head.refinement.parameters(), lr=1e-4 if calibrated else 3e-4, weight_decay=1e-4)
    for step in range(1, steps + 1):
        scene = (step - 1) % len(VIEWS)
        indices = tensor(rng.choice(width, BATCH, replace=False).astype(np.int64) + width * scene, DEVICE)
        *inputs, target = (value[indices] for value in values)
        if calibrated:
            direction, gain = head.direction_and_gain(*inputs)
            loss = calibrated_risk(frontend, direction, target, gain)
        else:
            loss = bias_risk(frontend, head.removed_delta(*inputs), target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(head.refinement.parameters(), 1., error_if_nonfinite=True)
        if step == FIRST_NOISY_UPDATE and not grad > 0:
            raise ValueError('Exact feasible shape target must produce a nonzero gradient')
        optimizer.step()
        if step <= FIRST_NOISY_UPDATE or step % 320 == 0:
            print('OBSERVATION_EXACT_SHAPE_UPDATE', step, float(loss.detach()), flush=True)

    del values
    with (root / 'observation-anchor.pt').open('xb') as stream:
        torch.save(head.refinement.state_dict(), stream)
    scores, prior = {}, {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for scene in (VIEWS[0], VIEWS[1], VIEWS[-1]):
            views = batch_views(data, ids, rx, holdout, scene, pool)
            if calibrated:
                views = list(views)
                prior[scene] = heldout_summary(parent, dura, threshold, frontend, views, track_direction=True)
            scores[scene] = heldout_summary(head, dura, threshold, frontend, views, track_direction=calibrated)
    holdout_record = dict(source_role='U_s', target_reads=0, by_scene=scores, metrics=list(METRICS))
    if calibrated:
        holdout_record['direction_parent_by_scene'] = prior
    write(root / 'source-u-holdout.json', holdout_record)
    write(root / 'fit.json', dict(status='SOURCE_FROZEN', seed=SEED, steps=steps, threshold=threshold,
          source_role='U_s', physical_packets=int(panels.size), clean_calibration=cal_count,
          calibration_reused=True, heldout_packets=len(holdout), student_views=2,
          parameters=sum(p.numel() for p in head.parameters()),
          trainable_parameters=sum(p.numel() for p in head.refinement.parameters()),
          target_reads=0, F_reads=0, TX_reads=0, V_reads=0,
          source_contract=contract['protocol'], parent=DURA_RUN, paired_identity=True, peer_reference=True,
          expanded_peer=True, center_phase=True, wiener_exact_shape=True, exact_shape_parent=WIENER_SHAPE_RUN,
          exact_peer=peer, direction_calibrated=calibrated,
          direction_parent=WIENER_EXACT_PEER_RUN if calibrated else None))
