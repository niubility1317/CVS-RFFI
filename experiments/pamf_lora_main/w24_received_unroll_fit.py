"""Fit the receive-domain residual stages on legal source-only simulation."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write

from .full_packet_views import source_role
from .w24_multiscale_phase_fit import balanced_complex_error, recovery_views
from .w24_observation_anchor_run import (
    BATCH, DEVICE, DURA_RUN, MULTISCALE_COMPLEX_RUN, SEED, VIEWS, dura_model, frozen_head,
    source_contract, source_tools,
)
from .w24_observation_exact_fit import PRIVATE_PANEL_SEED, batch_views, exact_panels
from .w24_observation_residual import keep_low_noise, observation_context, offband_power
from .w24_received_spectral_peer import ReceivedSpectralPeer
from .w24_received_unroll import ReceivedResidualUnroll
from .w24_solver_amplitude_fit import readout_error


STEPS = 4096
FIT_FILE = 'solver-received-unroll.pt'
FIT_CONTRACT = 'source_simulator_received_unroll_v1'
METRICS = ('anchor_error', 'first_stage_error', 'second_stage_error', 'exact_second_stage_error')
PEER_METRICS = ('anchor_error', 'private_error', 'joint_error', 'exact_joint_error')


def definition(rt):
    if rt.get('received_spectral_peer', False):
        return ReceivedSpectralPeer, 'solver-spectral-peer.pt', 'source_simulator_spectral_peer_v1', PEER_METRICS, 'readouts'
    return ReceivedResidualUnroll, FIT_FILE, FIT_CONTRACT, METRICS, 'stages'


@torch.no_grad()
def examples(dura, head, threshold, raw, exact):
    scale, observed, *_, predicted = observation_context(dura, raw)
    active = offband_power(observed) > threshold
    removed = keep_low_noise(torch.zeros_like(observed), head(observed, predicted), active)
    return observed, observed - removed, removed, exact / scale, active


def stage_loss(refiner, frontend, observed, anchor, removed, exact):
    expected = refiner.constrain(exact - anchor, anchor, removed)
    reference_power = readout_error(frontend, anchor, exact).detach().clamp_min(1e-5)
    losses = []
    for estimate in refiner(observed, anchor, removed):
        native = balanced_complex_error(estimate - anchor, expected, anchor).mean()
        visible = (readout_error(frontend, estimate, exact) / reference_power).mean()
        losses.append(.4 * native + .6 * visible)
    return .35 * losses[0] + .65 * losses[1]


def quiet_example(observed, exact, active):
    removed = keep_low_noise(torch.zeros_like(observed), observed - exact, active)
    return observed, exact, removed, exact


@torch.no_grad()
def holdout(refiner, dura, head, threshold, frontend, batches):
    rows = []
    for raw, _, exact, _ in batches:
        observed, anchor, removed, reference, active = examples(dura, head, threshold, raw, exact)
        first, second = refiner(observed, anchor, removed)
        _, quiet = refiner(*quiet_example(observed, reference, active)[:3])
        errors = [readout_error(frontend, wave, reference) for wave in (anchor, first, second, quiet)]
        rows.extend(torch.stack(errors, dim=-1).tolist())
    data = np.asarray(rows)
    if data.shape[1:] != (len(METRICS),) or not np.isfinite(data).all():
        raise ValueError('Nonfinite received unroll holdout')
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
    constructor, filename, objective, metric_names, count_name = definition(rt)
    refiner = constructor().to(DEVICE)
    view_builder = partial(recovery_views, cross_channel=True)

    with ThreadPoolExecutor(max_workers=6) as workers:
        raw, peer, reference, peer_reference = next(batch_views(data, ids, rx, panels[-1, :1], VIEWS[-1], workers,
                                                               view_builder=view_builder))
        observed, anchor, removed, exact, _ = examples(dura, head, threshold, raw, reference)
        if (torch.equal(raw, peer) or torch.equal(reference, peer_reference) or not removed.abs().any()
                or not all(torch.equal(estimate, anchor) for estimate in refiner(observed, anchor, removed))
                or not stage_loss(refiner, frontend, observed, anchor, removed, exact).isfinite()):
            raise ValueError('Real R73 source smoke needs separate channels and exact identity at initialization')
        write(root / 'smoke.json', dict(status='PASS', source_role='U_s', target_reads=0, parent=MULTISCALE_COMPLEX_RUN,
            independent_channel=True, zero_step_identity=True))
        print('OBSERVATION_RECEIVED_UNROLL_SMOKE PASS', flush=True)

        caches = ([], [], [])
        for scene, rows in zip(VIEWS, panels, strict=True):
            for raw, peer, reference, peer_reference in batch_views(data, ids, rx, rows, scene, workers,
                                                                   view_builder=view_builder):
                observed, anchor, removed, exact, active = examples(dura, head, threshold, raw, reference)
                other = examples(dura, head, threshold, peer, peer_reference)
                quiet = quiet_example(observed, exact, active)
                for cache, values in zip(caches, ((observed, anchor, removed, exact), other[:4], quiet), strict=True):
                    cache.append(tuple(value.cpu() for value in values))
            print('OBSERVATION_RECEIVED_UNROLL_CACHE', scene, len(rows), flush=True)
    pools = tuple(tuple(torch.cat(column) for column in zip(*cache, strict=True)) for cache in caches)
    del caches

    rng = np.random.default_rng(PRIVATE_PANEL_SEED + 1)
    optimizer = torch.optim.AdamW(refiner.parameters(), lr=1e-4, weight_decay=1e-4)
    width = panels.shape[1]
    for step in range(1, STEPS + 1):
        scene = (step - 1) % len(VIEWS)
        indices = torch.tensor((rng.choice(width, BATCH, replace=False) + width * scene).tolist(), dtype=torch.long)
        first, second, quiet = (stage_loss(refiner, frontend, *(column[indices].to(DEVICE) for column in pool))
                                for pool in pools)
        risk = .45 * first + .45 * second + .1 * quiet
        optimizer.zero_grad(set_to_none=True)
        risk.backward()
        grad = torch.nn.utils.clip_grad_norm_(refiner.parameters(), 1., error_if_nonfinite=True)
        if step == 2 and not grad > 0:
            raise ValueError('First practical receive-domain residual update needs a nonzero gradient')
        optimizer.step()
        if step <= 2 or step % 512 == 0:
            print('OBSERVATION_RECEIVED_UNROLL_UPDATE', step, float(risk.detach()), flush=True)
    del pools

    with (root / filename).open('xb') as stream:
        torch.save(refiner.state_dict(), stream)
    with ThreadPoolExecutor(max_workers=6) as workers:
        moments = {scene: holdout(refiner, dura, head, threshold, frontend, batch_views(
            data, ids, rx, excluded, scene, workers, view_builder=view_builder,
        )) for scene in (VIEWS[0], VIEWS[1], VIEWS[-1])}
    write(root / 'source-u-holdout.json', dict(source_role='U_s', target_reads=0, metrics=list(metric_names), by_scene=moments))
    write(root / 'fit.json', dict(
        status='SOURCE_FROZEN', objective=objective, seed=SEED, steps=STEPS, threshold=threshold,
        source_role='U_s', parameters=sum(p.numel() for p in refiner.parameters()),
        source_contract=contract['protocol'], parent=DURA_RUN, recovery_parent=MULTISCALE_COMPLEX_RUN,
        physical_packets=int(panels.size), heldout_packets=len(excluded), clean_calibration=calibration,
        exact_input_supervision=True, independent_channel=True, target_reads=0, F_reads=0, TX_reads=0, V_reads=0,
        **{count_name: 2},
    ))


def frozen_received_unroll(rt, contract, threshold):
    root = Path(rt['run_root'])
    record, smoke = read(root / 'fit.json'), read(root / 'smoke.json')
    constructor, filename, objective, _, count_name = definition(rt)
    keys = ('status', 'objective', 'seed', 'steps', count_name, 'threshold', 'source_role', 'source_contract', 'parent',
            'recovery_parent')
    expected = ('SOURCE_FROZEN', objective, SEED, STEPS, 2, threshold, 'U_s', contract['protocol'], DURA_RUN, MULTISCALE_COMPLEX_RUN)
    if (smoke['status'] != 'PASS' or not smoke['zero_step_identity'] or not record['exact_input_supervision']
            or not record['independent_channel'] or tuple(record[key] for key in keys) != expected
            or any(record[key] for key in ('F_reads', 'TX_reads', 'V_reads', 'target_reads'))):
        raise ValueError('Expected frozen source-only receive-domain residual stages matched to R73')
    refiner = constructor().to(DEVICE)
    refiner.load_state_dict(torch.load(root / filename, map_location=DEVICE, weights_only=True))
    return refiner.eval().requires_grad_(False)
