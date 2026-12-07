"""Train private waveform response from independently re-noised source views."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from experiments.cric_dura_comparison.io import tensor, write

from .full_packet_views import source_role
from .w24_observation_anchor_run import (
    BATCH, DEVICE, DURA_RUN, EDGE, FIRST_NOISY_UPDATE, SEED, TRAIN_NAMESPACE, VIEWS, WIENER_SHAPE_RUN,
    as_iq, bind_redraw_simulator, components, dura_model, exact_shape_parent, fit_observations, source_contract,
    source_tools, update_budget, variants,
)
from .w24_observation_debias_fit import bias_risk
from .w24_observation_exact_fit import PRIVATE_PANEL_SEED, batch_views, exact_panels, signed_direction_risk
from .w24_observation_residual import (
    WienerPrivateResponseRefinement, observation_context, offband_power, private_chirp_edit, private_chirp_geometry,
)


METRICS = ('parent_private_error_power', 'corrected_private_error_power', 'parent_pair_error_power',
           'corrected_pair_error_power', 'parent_center_error_power', 'corrected_center_error_power')


def independent_views(scene, packet):
    primary, reference, redraw = fit_observations(TRAIN_NAMESPACE, scene, packet, redraw=True)
    return primary, redraw, reference


@torch.no_grad()
def private_terms(head, dura, raw, reference):
    scale, observed, *_, predicted = observation_context(dura, raw)
    removed, variance = head.parent_terms(observed, predicted)
    baseline = observed - removed
    geometry = private_chirp_geometry(baseline)
    target = private_chirp_edit(baseline - reference / scale, *geometry)
    return (observed, predicted, removed, variance), geometry, target, scale


def private_response_risk(frontend, first, second, target_first, target_second, ratio):
    estimate_pair = first - second * ratio
    target_pair = target_first - target_second * ratio
    center = tuple(frontend.aperture(x)[..., :-2 * EDGE] for x in (estimate_pair, target_pair))
    single = (bias_risk(frontend, first, target_first) + bias_risk(frontend, second, target_second)) * .5
    return .55 * single + .45 * bias_risk(frontend, estimate_pair, target_pair) + .35 * signed_direction_risk(*center)


def paired_estimate(head, features, indices):
    observed, predicted, removed, variance, unit, axis, inverse, target, scale = (x[indices] for x in features)
    edit = head.removed_delta(observed, predicted, removed, variance, geometry=(unit, axis, inverse))
    return edit, target, scale


@torch.no_grad()
def private_holdout(head, dura, threshold, frontend, observations):
    moments = []
    for primary, redraw, reference in observations:
        values = []
        for raw in (primary, redraw):
            inputs, geometry, target, scale = private_terms(head, dura, raw, reference)
            active = (offband_power(inputs[0]) > threshold)[:, None]
            edit = head.removed_delta(*inputs, geometry=geometry)
            correction = torch.where(active, edit, 0)
            private = torch.where(active, target, 0)
            error = inputs[0] - torch.where(active, inputs[2], 0) - reference / scale
            values.append((private, private - correction, error, error - correction, scale))
        before, after = values
        ratio = after[-1] / before[-1]
        pair = tuple(x - y * ratio for x, y in zip(before[:2], after[:2], strict=True))
        errors = (*before[:2], *pair, *before[2:4])
        power = [frontend.aperture(x)[..., :-2 * EDGE].abs().square().mean((-2, -1)) for x in errors]
        moments.extend(torch.stack(power, dim=-1).tolist())
    values = np.asarray(moments)
    if not np.isfinite(values).all():
        raise ValueError('Private response holdout metrics must be finite')
    return dict(n=len(values), mean_center_power=values.mean(0).tolist(),
                median_center_power=np.median(values, axis=0).tolist())


def fit_private_response(rt):
    root, source = (Path(rt[key]) for key in ('run_root', 'source_root'))
    contract = source_contract(source)
    data, rx, ids, _ = source_role(source, contract, 'U_s')
    parent, threshold = exact_shape_parent(rt, contract)
    if not 0 < threshold < 1:
        raise ValueError('The frozen R31 source gate is invalid')
    torch.manual_seed(SEED)
    head = WienerPrivateResponseRefinement(parent).to(DEVICE)
    dura = dura_model(Path(rt['dura_parent']), contract, DEVICE).eval().requires_grad_(False)
    frontend, _ = source_tools(rt, DEVICE)
    frontend.requires_grad_(False)
    panels, holdout, cal_count = exact_panels(rx, private=True)

    i = panels[-1, 0]
    packet = ids[i], rx[i], data[i]
    original, exact = components(TRAIN_NAMESPACE, VIEWS[-1], packet)
    bind_redraw_simulator(rt['release_root'])
    primary, redraw, reference = independent_views(VIEWS[-1], packet)
    if not (np.array_equal(primary, original) and np.array_equal(reference, exact)
            and not np.array_equal(primary, redraw) and not np.allclose((primary + redraw) * .5, reference)):
        raise ValueError('Fresh noise must keep the real primary and clean reference without reusing its draw')
    raw, other, quiet = (as_iq(x[None]) for x in (primary, redraw, reference))
    with torch.no_grad():
        first, second = (private_terms(head, dura, x, quiet) for x in (raw, other))
        initial = [head.removed_delta(*x[0], geometry=x[1]) for x in (first, second)]
        outputs, _ = variants(raw, head, dura, threshold, phase_anchor=True)
        expected, _ = variants(raw, parent, dura, threshold, phase_anchor=True)
        risk = private_response_risk(frontend, *initial, first[2], second[2], second[3] / first[3])
        if (not risk.isfinite() or not risk > 0 or any(torch.count_nonzero(x) for x in initial)
                or any(not x.isfinite().all() or not torch.equal(x, y) for x, y in zip(outputs, expected, strict=True))):
            raise ValueError('Real private-response smoke must reproduce R31 and have a finite nonzero teacher')
    write(root / 'smoke.json', dict(status='PASS', source_role='U_s', target_reads=0, r31_initial_parity=True,
                                    independent_student_noise=True))
    print('OBSERVATION_PRIVATE_RESPONSE_SMOKE PASS', flush=True)

    primary_cache, redraw_cache = [], []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for scene, rows in zip(VIEWS, panels, strict=True):
            for raw, other, reference in batch_views(data, ids, rx, rows, scene, pool, view_builder=independent_views):
                for view, cache in ((raw, primary_cache), (other, redraw_cache)):
                    inputs, geometry, target, scale = private_terms(head, dura, view, reference)
                    cache.append((*inputs, *geometry, target, scale))
            print('OBSERVATION_PRIVATE_RESPONSE_CACHE', scene, len(rows), flush=True)
    primary_values = tuple(torch.cat(x) for x in zip(*primary_cache, strict=True))
    del primary_cache
    redraw_values = tuple(torch.cat(x) for x in zip(*redraw_cache, strict=True))
    del redraw_cache
    steps, width = update_budget(rt), panels.shape[1]
    rng = np.random.default_rng(PRIVATE_PANEL_SEED + 1)
    optimizer = torch.optim.AdamW(head.refinement.parameters(), lr=2e-4, weight_decay=1e-4)
    for step in range(1, steps + 1):
        scene = (step - 1) % len(VIEWS)
        indices = tensor(rng.choice(width, BATCH, replace=False).astype(np.int64) + width * scene, DEVICE)
        first, target_first, scale_first = paired_estimate(head, primary_values, indices)
        second, target_second, scale_second = paired_estimate(head, redraw_values, indices)
        loss = private_response_risk(frontend, first, second, target_first, target_second, scale_second / scale_first)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(head.refinement.parameters(), 1., error_if_nonfinite=True)
        if step == FIRST_NOISY_UPDATE and not grad > 0:
            raise ValueError('First noisy paired private target must produce nonzero gradients')
        optimizer.step()
        if step <= FIRST_NOISY_UPDATE or step % 320 == 0:
            print('OBSERVATION_PRIVATE_RESPONSE_UPDATE', step, float(loss.detach()), flush=True)

    del primary_values, redraw_values
    with (root / 'observation-anchor.pt').open('xb') as stream:
        torch.save(head.refinement.state_dict(), stream)
    with ThreadPoolExecutor(max_workers=6) as pool:
        scores = {scene: private_holdout(head, dura, threshold, frontend, batch_views(
            data, ids, rx, holdout, scene, pool, view_builder=independent_views,
        )) for scene in (VIEWS[0], VIEWS[1], VIEWS[-1])}
    write(root / 'source-u-holdout.json', dict(source_role='U_s', target_reads=0, metrics=list(METRICS), by_scene=scores))
    write(root / 'fit.json', dict(status='SOURCE_FROZEN', seed=SEED, steps=steps, threshold=threshold,
          source_role='U_s', physical_packets=int(panels.size), clean_calibration=cal_count, calibration_reused=True,
          heldout_packets=len(holdout), student_views=2, independent_student_noise=True,
          parameters=sum(p.numel() for p in head.parameters()),
          trainable_parameters=sum(p.numel() for p in head.refinement.parameters()),
          target_reads=0, F_reads=0, TX_reads=0, V_reads=0, source_contract=contract['protocol'], parent=DURA_RUN,
          paired_identity=True, peer_reference=True, expanded_peer=True, center_phase=True, noise_redraw=True,
          wiener_exact_shape=True, exact_shape_parent=WIENER_SHAPE_RUN, private_response=True))
