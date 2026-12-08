"""Fit the LoRa amplitude gate using legal source IQ and simulator references."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, tensor, write

from .full_packet_views import source_role
from .w24_observation_anchor_run import (
    BATCH, DEVICE, DURA_RUN, EDGE, SEED, TRAIN_NAMESPACE, VIEWS, WIENER_SHAPE_RUN, as_iq,
    bind_redraw_simulator, components, dura_model, exact_shape_parent, source_contract, source_tools, update_budget,
)
from .w24_observation_exact_fit import PRIVATE_PANEL_SEED, batch_views, exact_panels
from .w24_observation_private_fit import independent_views
from .w24_observation_residual import (
    anchored_unroll, keep_low_noise, observation_context, offband_power, phase_preserving_projection,
)
from .w24_solver_amplitude import (
    SolverAmplitudeGate, amplitude_features, amplitude_gate_loss, amplitude_mix, optimal_amplitude_weight,
)


FIT_CONTRACT = 'source_simulator_amplitude_gate_v1'
FIT_FILE = 'solver-amplitude.pt'
METRICS = ('measured_error', 'solver_error', 'gated_error', 'native_oracle_error',
           'exact_input_solver_error', 'exact_input_gated_error', 'mean_gain')


@torch.no_grad()
def prepared_views(dura, residual, threshold, raw, exact, *, include_exact=False):
    scale, observed, received, coarse, action, variance, predicted = observation_context(dura, raw)
    reference = exact / scale
    active = offband_power(observed) > threshold

    def build(candidate, removed):
        proposal = anchored_unroll(dura, received, coarse, action, variance, candidate, removed,
                                   projection=phase_preserving_projection)
        solved = keep_low_noise(candidate, proposal, active)
        feat = amplitude_features(observed, candidate, solved, predicted, variance)
        return feat, candidate, solved, reference

    removed = keep_low_noise(torch.zeros_like(observed), residual(observed, predicted), active)
    ordinary = build(observed - removed, removed)
    return (ordinary, build(reference, observed - reference)) if include_exact else (ordinary,)


def readout_error(frontend, estimate, exact):
    return frontend.aperture(estimate - exact)[..., :-2 * EDGE].abs().square().mean((-2, -1))


def view_loss(gate, frontend, features, measured, solved, reference):
    raw_weight = gate(features)
    update = amplitude_mix(measured, solved, raw_weight)
    visible = readout_error(frontend, update, reference)
    scale = readout_error(frontend, measured, reference).detach() + 1e-5
    return .65 * amplitude_gate_loss(raw_weight, measured, solved, reference) + .35 * (visible / scale).mean()


@torch.no_grad()
def heldout(gate, dura, residual, threshold, frontend, batches):
    moments = []
    for raw, _, reference in batches:
        ordinary, quiet = prepared_views(dura, residual, threshold, raw, reference, include_exact=True)
        features, measured, solved, exact = ordinary
        weight = gate(features).clamp(0, 1)
        gated = amplitude_mix(measured, solved, weight)
        oracle, _ = optimal_amplitude_weight(measured, solved, exact)
        quiet_features, quiet_measured, quiet_solved, _ = quiet
        quiet_gated = amplitude_mix(quiet_measured, quiet_solved, gate(quiet_features))
        waves = (measured, solved, gated, amplitude_mix(measured, solved, oracle), quiet_solved, quiet_gated)
        errors = [readout_error(frontend, wave, exact) for wave in waves]
        moments.extend(torch.stack((*errors, weight.mean((-2, -1))), dim=-1).tolist())
    matrix = np.asarray(moments)
    if matrix.shape[1:] != (len(METRICS),) or not np.isfinite(matrix).all():
        raise ValueError('Nonfinite amplitude-gate holdout')
    return dict(n=len(matrix), mean_center_power=matrix.mean(0).tolist(),
                median_center_power=np.median(matrix, axis=0).tolist())


def fit(rt):
    root, source = (Path(rt[key]) for key in ('run_root', 'source_root'))
    contract = source_contract(source)
    data, rx, ids, _ = source_role(source, contract, 'U_s')
    residual, threshold = exact_shape_parent(rt, contract)
    residual.requires_grad_(False)
    dura = dura_model(Path(rt['dura_parent']), contract, DEVICE).eval().requires_grad_(False)
    frontend, _ = source_tools(rt, DEVICE)
    frontend.requires_grad_(False)
    panels, holdout, cal_count = exact_panels(rx, private=True)
    torch.manual_seed(SEED)
    gate = SolverAmplitudeGate().to(DEVICE)

    row = panels[-1, 0]
    packet = ids[row], rx[row], data[row]
    observed, reference = components(TRAIN_NAMESPACE, VIEWS[-1], packet)
    bind_redraw_simulator(rt['release_root'])
    primary, redraw, exact = independent_views(VIEWS[-1], packet)
    if not (np.array_equal(primary, observed) and np.array_equal(reference, exact)
            and not np.array_equal(primary, redraw) and not np.allclose((primary + redraw) * .5, exact)):
        raise ValueError('Amplitude gate needs unchanged primary replay and an independent source redraw')
    raw, exact = (as_iq(wave[None]) for wave in (primary, exact))
    feats, measured, solved, true = prepared_views(dura, residual, threshold, raw, exact)[0]
    weight = gate(feats)
    if (not torch.equal(amplitude_mix(measured, solved, weight), solved)
            or not torch.equal(amplitude_mix(measured, solved, torch.zeros_like(weight)), measured)
            or torch.equal(measured, solved) or not torch.isfinite(view_loss(gate, frontend, feats, measured, solved, true))):
        raise ValueError('Real source amplitude smoke failed R31 endpoints or teacher')
    write(root / 'smoke.json', dict(status='PASS', source_role='U_s', target_reads=0, solver_amplitude_gate=True,
          r31_initial_parity=True, independent_student_noise=True))
    print('OBSERVATION_AMPLITUDE_GATE_SMOKE PASS', flush=True)

    caches = ([], [], [])
    with ThreadPoolExecutor(max_workers=6) as pool:
        for scene, rows in zip(VIEWS, panels, strict=True):
            for primary, other, ref in batch_views(data, ids, rx, rows, scene, pool, view_builder=independent_views):
                ordinary, quiet = prepared_views(dura, residual, threshold, primary, ref, include_exact=True)
                redraw, = prepared_views(dura, residual, threshold, other, ref)
                for cache, fields in zip(caches, (ordinary, redraw, quiet), strict=True):
                    cache.append(fields)
            print('OBSERVATION_AMPLITUDE_GATE_CACHE', scene, len(rows), flush=True)
    pools = tuple(tuple(torch.cat(field) for field in zip(*rows, strict=True)) for rows in caches)
    del caches
    generator = np.random.default_rng(PRIVATE_PANEL_SEED + 1)
    steps, width = update_budget(rt), panels.shape[1]
    optimizer = torch.optim.AdamW(gate.parameters(), lr=2e-4, weight_decay=1e-4)
    for step in range(1, steps + 1):
        scene = (step - 1) % len(VIEWS)
        indices = tensor(generator.choice(width, BATCH, replace=False).astype(np.int64) + width * scene, DEVICE)
        risks = (view_loss(gate, frontend, *(field[indices] for field in values)) for values in pools)
        first, second, exact_risk = risks
        loss = .4 * first + .4 * second + .2 * exact_risk
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(gate.parameters(), 1., error_if_nonfinite=True)
        if step == VIEWS.index('practical_high') + 1 and not grad > 0:
            raise ValueError('The first noisy amplitude update must have a nonzero gradient')
        optimizer.step()
        if step <= 2 or step % 320 == 0:
            print('OBSERVATION_AMPLITUDE_GATE_UPDATE', step, float(loss.detach()), flush=True)
    del pools
    with (root / FIT_FILE).open('xb') as file:
        torch.save(gate.state_dict(), file)
    with ThreadPoolExecutor(max_workers=6) as pool:
        moments = {
            scene: heldout(gate, dura, residual, threshold, frontend, batch_views(
                data, ids, rx, holdout, scene, pool, view_builder=independent_views,
            )) for scene in (VIEWS[0], VIEWS[1], VIEWS[-1])
        }
    write(root / 'source-u-holdout.json', dict(source_role='U_s', target_reads=0, metrics=list(METRICS), by_scene=moments))
    write(root / 'fit.json', dict(
        status='SOURCE_FROZEN', objective=FIT_CONTRACT, solver_amplitude_gate=True, seed=SEED, steps=steps,
        threshold=threshold, source_role='U_s', physical_packets=int(panels.size), heldout_packets=len(holdout),
        calibration_reused=True, clean_calibration=cal_count, student_views=2, exact_input_supervision=True,
        parameters=sum(p.numel() for p in gate.parameters()),
        trainable_parameters=sum(p.numel() for p in gate.parameters()), source_contract=contract['protocol'],
        parent=DURA_RUN, r31_parent=WIENER_SHAPE_RUN, target_reads=0, F_reads=0, TX_reads=0, V_reads=0,
    ))


def frozen_gate(rt, contract, threshold):
    root = Path(rt['run_root'])
    record = read(root / 'fit.json')
    smoke = read(root / 'smoke.json')
    if (rt['fit_root'] != str(root) or not smoke.get('r31_initial_parity') or smoke['status'] != 'PASS'
            or (record['status'], record['objective'], record['source_contract'], record['threshold'],
                record['r31_parent'], record['parent'], record['steps'], record['seed'], record['source_role'])
            != ('SOURCE_FROZEN', FIT_CONTRACT, contract['protocol'], threshold,
                WIENER_SHAPE_RUN, DURA_RUN, update_budget(rt), SEED, 'U_s')
            or not record['exact_input_supervision']
            or any(record[key] for key in ('F_reads', 'TX_reads', 'V_reads', 'target_reads'))):
        raise ValueError('Expected a frozen source-only amplitude gate and the same R31 input')
    gate = SolverAmplitudeGate().to(DEVICE)
    gate.load_state_dict(torch.load(root / FIT_FILE, map_location=DEVICE, weights_only=True))
    return gate.eval().requires_grad_(False)
