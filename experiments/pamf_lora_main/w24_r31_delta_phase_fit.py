"""Train the same-dose correction-phase calibrator with exact source IQ."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments.cric_dura_comparison.io import read, write
from .full_packet_views import source_role
from .w24_observation_anchor_run import (
    DEVICE, SEED, VIEWS, bind_redraw_simulator, dura_model, exact_shape_parent, source_contract,
)
from .w24_observation_exact_fit import exact_panels
from .w24_observation_residual import chirp_shape
from .w24_r31_aperture_writeback import ApertureMetric
from .w24_r31_consensus import packet_mse
from .w24_r31_consensus_fit import FrozenConsensus
from .w24_r31_delta_phase import (
    AXES, DELTA_PHASE_MODES, PHASE_PREFERENCE_ARM, DeltaPhaseCalibrator, phase_basis, phase_probes, phase_teacher, phase_wave,
    rotate_on_cap,
)
from .w24_r31_direction_metric import Start, starting_state
from .w24_r31_direction_metric_fit import active_mean, alignment, posterior_parent
from .w24_r31_direction_ranking import preference_loss
from .w24_r31_joint_moments_fit import redraw_difference
from .w24_r31_native_transfer_fit import example
from .w24_r31_paired_private_fit import draw_pair, pair_batches


WEIGHTS = 'r31-delta-phase.pt'
STEPS = 2048
FIT_BATCH = 4
METRICS = (*(f'{mode}_w24_mse' for mode in (*DELTA_PHASE_MODES, 'phase_teacher')),
           'relative_coefficient_error', 'r188_phase_packet_agreement', 'full_phase_packet_agreement',
           'r188_phase_tile_agreement', 'full_phase_tile_agreement', 'r188_direction_cosine', 'full_direction_cosine')


def stamp(rt, contract):
    arm = rt['r31_native_transfer']
    return dict(objective='r188_native_delta_phase_fixed_dose_v1', transfer_arm=arm, preference=arm == PHASE_PREFERENCE_ARM,
                source_role='U_s', source_contract=contract['protocol'], axes_per_chirp=AXES,
                posterior_parent=Path(rt['writeback_parent']).name, seed=SEED, views_per_packet=2,
                F_reads=0, TX_reads=0, V_reads=0, target_reads=0)


@torch.no_grad()
def aperture_probes(metric, inputs, legacy, origin, basis, teacher_coefficients):
    positive, negative = zip(*phase_probes(inputs, legacy, origin, basis, teacher_coefficients), strict=True)
    first, second = (metric(torch.stack(points, dim=1)) for points in (positive, negative))
    return first - second, .5 * (first + second)


@torch.no_grad()
def prepare_views(example_fn, previous, metric, primary, reference, redraw):
    paired = []
    for raw in (primary, redraw):
        inputs, exact, _, _, scale = example_fn(raw, reference)
        nominal = previous.parent.head.details(*inputs)
        start = starting_state(previous.head, inputs, nominal.edit, nominal.origin)
        basis = phase_basis(inputs[2], start.legacy - nominal.origin)
        coefficients, teacher = phase_teacher(metric, inputs, start.legacy, nominal.origin, basis, exact)
        probes = aperture_probes(metric, inputs, start.legacy, nominal.origin, basis, coefficients)
        paired.append((*inputs, nominal.edit, nominal.origin, exact, scale, *start, coefficients, teacher, *probes))
    return tuple(torch.stack(waves, dim=1).cpu() for waves in zip(*paired, strict=True))


def unpack(columns):
    *inputs, nominal, origin, exact, scale, first, legacy, carrier, sigma, teacher_coeff, teacher, contrast, midpoint = (
        column.flatten(0, 1).to(DEVICE) for column in columns)
    return inputs, nominal, origin, exact, scale, Start(first, legacy, carrier, sigma), teacher_coeff, teacher, contrast, midpoint


def endpoints(network, metric, inputs, nominal, origin, start, *, all_outputs):
    basis = phase_basis(inputs[2], start.legacy - origin)
    coefficients = network(metric, inputs, origin, start, basis)
    tangent = phase_wave(basis, coefficients)
    full = rotate_on_cap(inputs, start.legacy, origin, tangent)
    if not all_outputs:
        return full, coefficients
    half = rotate_on_cap(inputs, start.legacy, origin, .5 * tangent)
    return (nominal, start.legacy, full, half), coefficients


class FrozenDeltaPhase(nn.Module):
    def __init__(self, prior, network, metric):
        super().__init__()
        self.prior, self.network, self.metric = prior, network, metric

    def forward(self, inputs, nominal, origin):
        start = starting_state(self.prior, inputs, nominal, origin)
        outputs, _ = endpoints(self.network, self.metric, inputs, nominal, origin, start, all_outputs=True)
        return outputs, None


def loss(metric, packed, end, estimated, *, preference):
    inputs, _, _, exact, scale, start, expected, teacher, contrast, midpoint = packed
    active = inputs[-1]
    target = metric(teacher - start.legacy)
    floor = packet_mse(target).clamp_min(3e-5)
    error = end - teacher
    coefficient = packet_mse(estimated - expected) / packet_mse(expected).clamp_min(1e-4)
    native = packet_mse(metric(error)) / floor
    paired = active & active.reshape(-1, 2).flip(1).flatten()
    difference = packet_mse(metric(redraw_difference(error, scale))) / floor
    cost = active_mean(.55 * native + .35 * coefficient, active) + .10 * active_mean(difference, paired)
    if preference:
        rank, _ = preference_loss(metric(end), metric(exact), contrast, midpoint, local=False)
        cost = cost + .35 * active_mean(rank, active)
    return cost


def verify(packed, outputs):
    inputs, nominal, origin, exact, scale, start, reference, teacher, contrast, _ = packed
    _, _, base, old, radius, active = inputs
    if not active.any() or not reference.abs().any() or not contrast.abs().any():
        raise ValueError('Source smoke needs a nonzero physically feasible phase teacher and probe')
    torch.testing.assert_close(outputs[0], nominal, atol=0., rtol=0.)
    for value in outputs[1:]:
        torch.testing.assert_close(value, start.legacy, atol=0., rtol=0.)
    agreed = redraw_difference(base + exact, scale)
    torch.testing.assert_close(agreed, torch.zeros_like(agreed), atol=2e-6, rtol=0.)
    verify_geometry(packed, (*outputs[2:], teacher))


def verify_geometry(packed, edits):
    inputs, _, origin, _, _, start, *_ = packed
    _, _, base, old, radius, active = inputs
    dose = (start.legacy - origin).norm(dim=-1)
    for edit in edits:
        if (not edit.isfinite().all() or edit[~active].count_nonzero()
                or ((old + edit).norm(dim=-1)[active] > radius[active] + 3e-5).any()):
            raise ValueError('Fixed-dose rotation exceeded the original budget or changed the bypass')
        torch.testing.assert_close(chirp_shape(edit, base), edit, atol=2e-6, rtol=2e-4)
        torch.testing.assert_close((edit - origin).norm(dim=-1), dose, atol=4e-5, rtol=5e-4)


def measurements(metric, packed, outputs, coefficients):
    _, _, origin, exact, _, _, teacher_coeff, teacher, contrast, midpoint = packed
    visible = tuple(packet_mse(metric(edit - exact)) for edit in (*outputs, teacher))
    coefficient = packet_mse(coefficients - teacher_coeff) / packet_mse(teacher_coeff).clamp_min(1e-4)
    exact_w24 = metric(exact)
    edits = tuple(metric(outputs[i]) for i in (1, 2))
    votes = tuple(preference_loss(edit, exact_w24, contrast, midpoint, local=local)[1]
                  for local in (False, True) for edit in edits)
    directions = tuple(alignment(outputs[i] - origin, teacher - origin) for i in (1, 2))
    return torch.stack((*visible, coefficient, *votes, *directions), dim=-1)


def fit(rt):
    root, source = (Path(rt[key]) for key in ('run_root', 'source_root'))
    contract = source_contract(source)
    data, receivers, ids, _ = source_role(source, contract, 'U_s')
    previous = posterior_parent(rt, contract)
    observer, threshold = exact_shape_parent(rt, contract)
    observer.eval().requires_grad_(False)
    dura = dura_model(Path(rt['dura_parent']), contract, DEVICE).eval().requires_grad_(False)
    metric = ApertureMetric(previous.parent.parent.aperture)
    example_fn = partial(example, observer, dura, threshold, previous.parent.parent)
    batch = partial(pair_batches, partial(prepare_views, example_fn, previous, metric), data, ids, receivers)
    panels, held, _ = exact_panels(receivers, private=True)
    bind_redraw_simulator(rt['release_root'])
    identity = stamp(rt, contract)
    criterion = partial(loss, metric, preference=identity['preference'])
    torch.manual_seed(SEED)
    network = DeltaPhaseCalibrator().to(DEVICE)

    def evaluate(packed, *, controls):
        inputs, nominal, origin, _, _, start, *_ = packed
        return endpoints(network, metric, inputs, nominal, origin, start, all_outputs=controls)

    with ThreadPoolExecutor(max_workers=6) as pool:
        index = panels[-1, 0]
        observed, exact, redraw = draw_pair(VIEWS[-1], (ids[index], receivers[index], data[index]))
        if np.array_equal(observed, redraw) or not np.isfinite(exact).all():
            raise ValueError('Phase calibration expects an independent source redraw')
        packed = unpack(next(batch(VIEWS[-1], panels[-1, :2], pool)))
        outputs, coefficients = evaluate(packed, controls=True)
        verify(packed, outputs)
        cost = criterion(packed, outputs[2], coefficients)
        gradient, = torch.autograd.grad(cost, network.output.weight)
        if not gradient.isfinite().all() or not gradient.count_nonzero():
            raise ValueError('Phase supervision did not train the dedicated readout')
        write(root / 'smoke.json', dict(identity, status='PASS'))
        print('R31_DELTA_PHASE_REAL_CHECKPOINT_SMOKE PASS', flush=True)
        del packed, outputs, coefficients, cost, gradient
        cache = []
        for scene, rows in zip(VIEWS, panels, strict=True):
            cache.append(tuple(torch.cat(items) for items in zip(*batch(scene, rows, pool), strict=True)))
            print('R31_DELTA_PHASE_CACHE', scene, len(rows), flush=True)

    optimizer = torch.optim.AdamW(network.parameters(), lr=2e-4, weight_decay=1e-4)
    rng = np.random.default_rng(SEED + 204)
    for step in range(1, STEPS + 1):
        scene = cache[(step - 1) % len(cache)]
        rows = torch.tensor(rng.choice(len(scene[0]), FIT_BATCH, replace=False).tolist(), dtype=torch.long)
        packed = unpack(tuple(value[rows] for value in scene))
        optimizer.zero_grad(set_to_none=True)
        output, coefficients = evaluate(packed, controls=False)
        value = criterion(packed, output, coefficients)
        value.backward()
        nn.utils.clip_grad_norm_(network.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step <= 2 or step % 128 == 0:
            print('R31_DELTA_PHASE_UPDATE', step, float(value.detach()), flush=True)

    del cache
    with (root / WEIGHTS).open('xb') as stream:
        torch.save(network.state_dict(), stream)
    network.eval().requires_grad_(False)
    evidence = {}
    with torch.no_grad(), ThreadPoolExecutor(max_workers=6) as pool:
        for scene in VIEWS:
            metrics = []
            for columns in batch(scene, held, pool):
                packed = unpack(columns)
                outputs, coefficients = evaluate(packed, controls=True)
                verify_geometry(packed, outputs[2:])
                metrics.append(measurements(metric, packed, outputs, coefficients).unflatten(0, (-1, 2))[:, 0])
            combined = torch.cat(metrics)
            if not combined.isfinite().all():
                raise ValueError('Nonfinite source-U phase diagnostics')
            evidence[scene] = dict(n=len(combined), mean=combined.mean(0).tolist())
    write(root / 'source-u-holdout.json', dict(metrics=METRICS, by_scene=evidence, target_reads=0))
    write(root / 'fit.json', dict(identity, status='SOURCE_FROZEN', physical_packets=panels.size, steps=STEPS,
                                heldout_packets=len(held), parameters=sum(p.numel() for p in network.parameters())))


def frozen_delta_phase(rt, contract):
    root = Path(rt['run_root'])
    identity = stamp(rt, contract)
    for filename, expected in (('smoke.json', dict(identity, status='PASS')),
                               ('fit.json', dict(identity, status='SOURCE_FROZEN', steps=STEPS))):
        evidence = read(root / filename)
        if any(evidence.get(key) != value for key, value in expected.items()):
            raise ValueError('Incomplete or incompatible source-U phase calibration')
    previous = posterior_parent(rt, contract)
    network = DeltaPhaseCalibrator().to(DEVICE)
    network.load_state_dict(torch.load(root / WEIGHTS, map_location=DEVICE, weights_only=True))
    metric = ApertureMetric(previous.parent.parent.aperture)
    return FrozenConsensus(previous.parent, FrozenDeltaPhase(previous.head, network, metric)).eval().requires_grad_(False)
