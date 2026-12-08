"""Train source-only acceptance of DURA edits in the received IQ domain."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_restoration.models import complex_iq

from .full_packet_views import source_role
from .w24_multiscale_phase_fit import recovery_views
from .w24_observation_anchor_run import (
    BATCH, DEVICE, DURA_RUN, MULTISCALE_COMPLEX_RUN, SEED, VIEWS, dura_model, frozen_head,
    source_contract, source_tools,
)
from .w24_observation_exact_fit import PRIVATE_PANEL_SEED, batch_views, exact_panels
from .w24_observation_residual import keep_low_noise, observation_context, offband_power
from .w24_solver_amplitude import (
    SolverAmplitudeGate, amplitude_features, amplitude_gate_loss, mix_received_update,
    optimal_amplitude_weight, project_received_update,
)
from .w24_solver_amplitude_fit import readout_error


STEPS = 2560
FIT_FILE = 'solver-received.pt'
FIT_CONTRACT = 'source_simulator_received_solver_gate_v1'
METRICS = ('measured_error', 'projected_error', 'gated_error', 'oracle_weight_error',
           'exact_input_projected_error', 'exact_input_gated_error', 'mean_gain')


@torch.no_grad()
def received_views(dura, head, threshold, raw, exact, *, include_exact=False):
    scale, observed, received, coarse, action, variance, predicted = observation_context(dura, raw)
    reference = exact / scale
    active = offband_power(observed) > threshold

    def fields(candidate, removed):
        latent = complex_iq(dura.unroll(received, coarse, action, variance, measurement=candidate))
        proposal = keep_low_noise(candidate, project_received_update(action, latent, candidate, removed), active)
        features = amplitude_features(observed, candidate, proposal, predicted, variance.log().clamp(-16, 4))
        return features, candidate, proposal, removed, reference

    removed = keep_low_noise(torch.zeros_like(observed), head(observed, predicted), active)
    ordinary = fields(observed - removed, removed)
    return (ordinary, fields(reference, observed - reference)) if include_exact else (ordinary,)


def gate_loss(gate, frontend, features, measured, proposal, removed, exact):
    weight = gate(features)
    output = mix_received_update(measured, proposal, removed, weight)
    baseline = readout_error(frontend, measured, exact).detach().clamp_min(1e-5)
    error = (readout_error(frontend, output, exact) / baseline).mean()
    return .65 * amplitude_gate_loss(weight, measured, proposal, exact) + .35 * error


@torch.no_grad()
def holdout(gate, dura, head, threshold, frontend, batches):
    rows = []
    for raw, _, exact, _ in batches:
        ordinary, quiet = received_views(dura, head, threshold, raw, exact, include_exact=True)
        features, measured, proposed, removed, reference = ordinary
        weight = gate(features).clamp(0, 1)
        oracle, _ = optimal_amplitude_weight(measured, proposed, reference)
        q_feature, q_measured, q_proposed, q_removed, _ = quiet
        signals = (measured, proposed, mix_received_update(measured, proposed, removed, weight),
                   mix_received_update(measured, proposed, removed, oracle), q_proposed,
                   mix_received_update(q_measured, q_proposed, q_removed, gate(q_feature)))
        errors = [readout_error(frontend, signal, reference) for signal in signals]
        rows.extend(torch.stack((*errors, weight.mean((-2, -1))), dim=-1).tolist())
    data = np.asarray(rows)
    if data.shape[1:] != (len(METRICS),) or not np.isfinite(data).all():
        raise ValueError('Nonfinite received-solver holdout')
    return dict(n=len(data), mean_center_power=data.mean(0).tolist(), median_center_power=np.median(data, axis=0).tolist())


def fit(rt):
    root, source = (Path(rt[key]) for key in ('run_root', 'source_root'))
    contract = source_contract(source)
    data, rx, ids, _ = source_role(source, contract, 'U_s')
    head, threshold = frozen_head(rt, contract)
    head.requires_grad_(False)
    dura = dura_model(Path(rt['dura_parent']), contract, DEVICE).eval().requires_grad_(False)
    frontend, _ = source_tools(rt, DEVICE)
    frontend.requires_grad_(False)
    panels, excluded, calibration = exact_panels(rx, private=True)
    torch.manual_seed(SEED)
    gate = SolverAmplitudeGate().to(DEVICE)
    torch.nn.init.constant_(gate.network[-1].bias, .05)

    view_builder = partial(recovery_views, cross_channel=True)
    with ThreadPoolExecutor(max_workers=6) as workers:
        raw, peer, reference, peer_reference = next(batch_views(data, ids, rx, panels[-1, :1], VIEWS[-1], workers,
                                                               view_builder=view_builder))
        features, measured, proposed, removed, exact = received_views(dura, head, threshold, raw, reference)[0]
        if (torch.equal(raw, peer) or torch.equal(reference, peer_reference) or torch.equal(measured, proposed)
                or not torch.equal(mix_received_update(measured, proposed, removed, torch.zeros_like(gate(features))), measured)
                or not gate_loss(gate, frontend, features, measured, proposed, removed, exact).isfinite()):
            raise ValueError('Real R73 source smoke needs separate channels and a finite received-domain solve')
        write(root / 'smoke.json', dict(status='PASS', source_role='U_s', target_reads=0, parent=MULTISCALE_COMPLEX_RUN,
            independent_channel=True, zero_gate_identity=True))
        print('OBSERVATION_RECEIVED_GATE_SMOKE PASS', flush=True)

        caches = ([], [], [])
        for scene, rows in zip(VIEWS, panels, strict=True):
            for raw, peer, reference, peer_reference in batch_views(data, ids, rx, rows, scene, workers,
                                                                   view_builder=view_builder):
                first, quiet = received_views(dura, head, threshold, raw, reference, include_exact=True)
                second, = received_views(dura, head, threshold, peer, peer_reference)
                for cache, values in zip(caches, (first, second, quiet), strict=True):
                    cache.append(tuple(value.cpu() for value in values))
            print('OBSERVATION_RECEIVED_GATE_CACHE', scene, len(rows), flush=True)
    pools = tuple(tuple(torch.cat(column) for column in zip(*cache, strict=True)) for cache in caches)
    del caches

    rng = np.random.default_rng(PRIVATE_PANEL_SEED + 1)
    optimizer = torch.optim.AdamW(gate.parameters(), lr=2e-4, weight_decay=1e-4)
    width = panels.shape[1]
    for step in range(1, STEPS + 1):
        scene = (step - 1) % len(VIEWS)
        indices = torch.tensor((rng.choice(width, BATCH, replace=False) + width * scene).tolist(), dtype=torch.long)
        first, second, exact = (gate_loss(gate, frontend, *(column[indices].to(DEVICE) for column in pool))
                                for pool in pools)
        risk = .4 * first + .4 * second + .2 * exact
        optimizer.zero_grad(set_to_none=True)
        risk.backward()
        grad = torch.nn.utils.clip_grad_norm_(gate.parameters(), 1., error_if_nonfinite=True)
        if step == 2 and not grad > 0:
            raise ValueError('First practical received-solver update must have a nonzero gradient')
        optimizer.step()
        if step <= 2 or step % 320 == 0:
            print('OBSERVATION_RECEIVED_GATE_UPDATE', step, float(risk.detach()), flush=True)
    del pools

    with (root / FIT_FILE).open('xb') as stream:
        torch.save(gate.state_dict(), stream)
    with ThreadPoolExecutor(max_workers=6) as workers:
        moments = {scene: holdout(gate, dura, head, threshold, frontend, batch_views(
            data, ids, rx, excluded, scene, workers, view_builder=view_builder,
        )) for scene in (VIEWS[0], VIEWS[1], VIEWS[-1])}
    write(root / 'source-u-holdout.json', dict(source_role='U_s', target_reads=0, metrics=list(METRICS), by_scene=moments))
    write(root / 'fit.json', dict(
        status='SOURCE_FROZEN', objective=FIT_CONTRACT, seed=SEED, steps=STEPS, threshold=threshold, source_role='U_s',
        parameters=sum(p.numel() for p in gate.parameters()), source_contract=contract['protocol'], parent=DURA_RUN,
        recovery_parent=MULTISCALE_COMPLEX_RUN, physical_packets=int(panels.size), heldout_packets=len(excluded),
        clean_calibration=calibration, exact_input_supervision=True, independent_channel=True,
        target_reads=0, F_reads=0, TX_reads=0, V_reads=0,
    ))


def frozen_received_gate(rt, contract, threshold):
    root = Path(rt['run_root'])
    record, smoke = read(root / 'fit.json'), read(root / 'smoke.json')
    if (smoke['status'] != 'PASS' or not smoke['zero_gate_identity'] or not record['exact_input_supervision']
            or not record['independent_channel'] or tuple(record[key] for key in (
                'status', 'objective', 'seed', 'steps', 'threshold', 'source_role', 'source_contract', 'parent', 'recovery_parent',
            )) != ('SOURCE_FROZEN', FIT_CONTRACT, SEED, STEPS, threshold, 'U_s', contract['protocol'], DURA_RUN, MULTISCALE_COMPLEX_RUN)
            or any(record[key] for key in ('F_reads', 'TX_reads', 'V_reads', 'target_reads'))):
        raise ValueError('Expected a frozen source-only received-solver gate matched to R73')
    gate = SolverAmplitudeGate().to(DEVICE)
    gate.load_state_dict(torch.load(root / FIT_FILE, map_location=DEVICE, weights_only=True))
    return gate.eval().requires_grad_(False)
