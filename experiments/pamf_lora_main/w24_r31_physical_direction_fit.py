"""Train corrections only in the local RF space measured by R194."""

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
from .w24_r31_direction_metric import DirectionRefinement, Start, starting_state
from .w24_r31_direction_metric_fit import active_mean, alignment, posterior_parent
from .w24_r31_fixed_dose import redirect_edit
from .w24_r31_joint_moments_fit import redraw_difference
from .w24_r31_local_signature import PHYSICAL_DIRECTION_MODES, TILE, SignatureSpace, local_refinement, readout, signature_space
from .w24_r31_native_transfer_fit import example
from .w24_r31_paired_private_fit import draw_pair, pair_batches
from .w24_r31_signed_coordinates import COORDINATE_ARMS, DRAW_COUNT, SPLIT_ARM, SignedNoiseCoordinates, sibling_components


FIT_FILE = 'r31-physical-direction.pt'
OBJECTIVE = 'r188_local_signature_matched_direction_v1'
STEPS = 2048
FIT_BATCH = 4
METRICS = (*(f'{mode}_w24_mse' for mode in PHYSICAL_DIRECTION_MODES), 'local_teacher_w24_mse',
           'legacy_component_error', 'full_component_error', 'half_component_error',
           'legacy_component_cosine', 'full_component_cosine', 'half_component_cosine')


def stamp(rt, contract):
    arm = rt['r31_native_transfer']
    objective = arm if arm in COORDINATE_ARMS else OBJECTIVE
    return dict(objective=objective, transfer_arm=arm, source_role='U_s',
                source_contract=contract['protocol'], posterior_parent=Path(rt['writeback_parent']).name,
                tile=TILE, views_per_packet=DRAW_COUNT if arm in COORDINATE_ARMS else 2,
                seed=SEED, F_reads=0, TX_reads=0, V_reads=0, target_reads=0)


def endpoints(head, inputs, nominal, origin, start, space, *, controls):
    delta = head.native_delta(inputs, nominal, origin, start)
    full = local_refinement(space, start.legacy, delta, inputs, nominal, origin, fraction=1.)
    if not controls:
        return full
    half = local_refinement(space, start.legacy, delta, inputs, nominal, origin, fraction=.5)
    return nominal, start.legacy, full, half


class FrozenPhysicalHead(nn.Module):
    def __init__(self, prior, direction):
        super().__init__()
        self.prior, self.direction = prior, direction

    def forward(self, inputs, nominal, origin):
        start = starting_state(self.prior, inputs, nominal, origin)
        base = inputs[2]
        space = signature_space(base + start.legacy, start.carrier, base, delayed=True)
        return endpoints(self.direction, inputs, nominal, origin, start, space, controls=True), None


@torch.no_grad()
def prepare_views(example_fn, previous, metric, primary, reference, *redraws):
    paired = []
    for raw in (primary, *redraws):
        inputs, exact, _, _, scale = example_fn(raw, reference)
        nominal = previous.parent.head.details(*inputs)
        start = starting_state(previous.head, inputs, nominal.edit, nominal.origin)
        space = signature_space(inputs[2] + start.legacy, start.carrier, inputs[2], delayed=True)
        first = redirect_edit(exact - nominal.origin, nominal.origin, nominal.edit, *inputs[2:])
        full = metric.project(exact, first, inputs, nominal.edit, nominal.origin, matched=True)
        local_teacher = readout(space, start.legacy, full, inputs, nominal.origin)[0]
        # Cache every chirp of the gain basis under its physical packet row.
        gain = space.gain.unflatten(0, (len(raw), -1))
        paired.append((*inputs, exact, nominal.edit, nominal.origin, scale, *start, space.rows, gain, local_teacher))
    return tuple(torch.stack(items, dim=1).cpu() for items in zip(*paired, strict=True))


def unpack(columns):
    *inputs, exact, nominal, origin, scale, first, legacy, carrier, sigma, rows, gain, teacher = (
        column.flatten(0, 1).to(DEVICE) for column in columns)
    space = SignatureSpace(rows, gain.flatten(0, 1))
    return inputs, exact, nominal, origin, scale, Start(first, legacy, carrier, sigma), space, teacher


def local_error(error, target):
    squared = error.abs().square().unflatten(-1, (-1, TILE)).mean(-1)
    power = target.abs().square().unflatten(-1, (-1, TILE)).mean(-1)
    floor = (.25 * power.mean(-1, keepdim=True)).clamp_min(1e-7)
    return (squared / power.maximum(floor)).mean(-1)


def loss(aperture, packed, estimate, *, coordinates=None, split=False):
    inputs, _, _, _, scale, start, space, teacher = packed
    active = inputs[-1]
    target = space.project(teacher - start.legacy)
    error = space.project(estimate - teacher)
    aperture_scale = packet_mse(aperture(teacher - start.legacy)).clamp_min(1e-6)
    native = local_error(error, target)
    visible = packet_mse(aperture(estimate - teacher)) / aperture_scale
    if coordinates is not None:
        direct = active_mean(.70 * native + .30 * visible, active)
        if not split:
            return direct
        stable, single, paired = sibling_components(space, target, scale, active)
        error_stable = local_error(space.project(coordinates[0]) - stable, target)
        error_single = local_error(space.project(coordinates[1]) - single, target)
        return direct + active_mean(.15 * error_stable + .05 * error_single, paired)
    pair_active = active & active.reshape(-1, 2).flip(1).flatten()
    pair_target = space.project(redraw_difference(target, scale))
    pair_error = space.project(redraw_difference(error, scale))
    return active_mean(.65 * native + .25 * visible, active) + .10 * active_mean(
        local_error(pair_error, pair_target), pair_active)


def measurements(aperture, packed, outputs):
    _, exact, _, _, _, start, space, teacher = packed
    roi_target = space.project(teacher - start.legacy)
    roi_estimates = tuple(space.project(edit - start.legacy) for edit in outputs[2:])
    visible = tuple(packet_mse(aperture(edit - exact)) for edit in (*outputs, teacher))
    component = tuple(packet_mse(estimate - roi_target) for estimate in (torch.zeros_like(roi_target), *roi_estimates))
    # Cosines compare the final projected edit, including the identical baseline component.
    teacher_component = space.project(teacher)
    direction = tuple(alignment(space.project(edit), teacher_component) for edit in outputs[1:])
    return torch.stack((*visible, *component, *direction), dim=-1)


def verify(packed, outputs, *, views=2):
    inputs, exact, nominal, origin, scale, start, space, teacher = packed
    _, _, base, old, radius, active = inputs
    if not active.any():
        raise ValueError('Physical direction smoke requires active real source U')
    torch.testing.assert_close(outputs[0], nominal, atol=0., rtol=0.)
    torch.testing.assert_close(outputs[1], start.legacy, atol=0., rtol=0.)
    for endpoint in outputs[2:]:
        torch.testing.assert_close(endpoint, start.legacy, atol=3e-6, rtol=5e-5)
    if views == 2:
        shared = redraw_difference(base + exact, scale)
    else:
        reference = ((base + exact) * scale).unflatten(0, (-1, views))
        shared = (reference - reference[:, :1]) / scale.unflatten(0, (-1, views))
    torch.testing.assert_close(shared, torch.zeros_like(shared), atol=2e-6, rtol=0.)
    dose = (nominal - origin).norm(dim=-1)
    for edit in (*outputs[2:], teacher):
        if (not edit.isfinite().all() or torch.count_nonzero(edit[~active])
                or ((old + edit).norm(dim=-1)[active] > radius[active] + 3e-5).any()):
            raise ValueError('Physical direction changes the bypass or exceeds the native budget')
        torch.testing.assert_close((edit - origin).norm(dim=-1), dose, atol=4e-5, rtol=5e-4)
        torch.testing.assert_close(chirp_shape(edit, base), edit, atol=3e-6, rtol=2e-4)
    projected = space.project(teacher - start.legacy)
    if not projected[active].abs().any():
        raise ValueError('Exact reference has no physical correction on the smoke packets')


def direction_model(arm):
    return (SignedNoiseCoordinates() if arm in COORDINATE_ARMS else DirectionRefinement()).to(DEVICE)


def estimate_fit(network, packed, *, coordinates, controls):
    inputs, _, nominal, origin, _, start, space, _ = packed
    if not coordinates or controls:
        return endpoints(network, inputs, nominal, origin, start, space, controls=controls), None
    parts = network.native_parts(inputs, nominal, origin, start)
    return local_refinement(space, start.legacy, parts[0] + parts[1], inputs, nominal, origin, fraction=1.), parts


def fit(rt):
    root, source = (Path(rt[key]) for key in ('run_root', 'source_root'))
    contract = source_contract(source)
    data, receivers, ids, _ = source_role(source, contract, 'U_s')
    previous = posterior_parent(rt, contract)
    observer, threshold = exact_shape_parent(rt, contract)
    observer.eval().requires_grad_(False)
    dura = dura_model(Path(rt['dura_parent']), contract, DEVICE).eval().requires_grad_(False)
    lift = previous.parent.parent.aperture
    aperture, metric = lift.aperture, ApertureMetric(lift)
    example_fn = partial(example, observer, dura, threshold, previous.parent.parent)
    panels, held, _ = exact_panels(receivers, private=True)
    bind_redraw_simulator(rt['release_root'])
    identity = stamp(rt, contract)
    arm = identity['transfer_arm']
    coordinates = arm in COORDINATE_ARMS
    views = identity['views_per_packet']
    draw = partial(draw_pair, redraw_count=views - 1)
    batch = partial(pair_batches, partial(prepare_views, example_fn, previous, metric), data, ids, receivers,
                    view_builder=draw)
    torch.manual_seed(SEED)
    network = direction_model(arm)

    with ThreadPoolExecutor(max_workers=6) as pool:
        index = panels[-1, 0]
        first, target, *redraws = draw(VIEWS[-1], (ids[index], receivers[index], data[index]))
        draws = (first, *redraws)
        if any(np.array_equal(a, b) for index, a in enumerate(draws) for b in draws[:index]) or not np.isfinite(target).all():
            raise ValueError('Physical direction needs distinct simulator draws of one known reference')
        packed = unpack(next(batch(VIEWS[-1], panels[-1, :2], pool)))
        outputs, _ = estimate_fit(network, packed, coordinates=coordinates, controls=True)
        verify(packed, outputs, views=views)
        output, parts = estimate_fit(network, packed, coordinates=coordinates, controls=False)
        if arm == SPLIT_ARM and not packed[0][-1].unflatten(0, (-1, views)).all(1).any():
            raise ValueError('Physical direction split smoke requires one jointly active physical packet')
        objective = loss(aperture, packed, output, coordinates=parts, split=arm == SPLIT_ARM)
        parameters = (network.stable.weight, network.private.weight) if coordinates else (network.field.direct.weight,)
        gradients = torch.autograd.grad(objective, parameters)
        if any(not value.isfinite().all() or not value.count_nonzero() for value in gradients):
            raise ValueError('Physical direction loss did not provide a finite nonzero gradient')
        write(root / 'smoke.json', dict(identity, status='PASS', observations=len(output)))
        print('R31_PHYSICAL_DIRECTION_REAL_CHECKPOINT_SMOKE PASS', flush=True)
        del packed, outputs, objective, gradients, output, parts
        cache = []
        for scene, rows in zip(VIEWS, panels, strict=True):
            cache.append(tuple(torch.cat(items) for items in zip(*batch(scene, rows, pool), strict=True)))
            print('R31_PHYSICAL_DIRECTION_CACHE', scene, len(rows), flush=True)

    optimizer = torch.optim.AdamW(network.parameters(), lr=2e-4, weight_decay=1e-4)
    rng = np.random.default_rng(SEED + 196)
    for step in range(1, STEPS + 1):
        scene = cache[(step - 1) % len(cache)]
        rows = torch.tensor(rng.choice(len(scene[0]), FIT_BATCH, replace=False).tolist(), dtype=torch.long)
        packed = unpack(tuple(value[rows] for value in scene))
        optimizer.zero_grad(set_to_none=True)
        output, parts = estimate_fit(network, packed, coordinates=coordinates, controls=False)
        objective = loss(aperture, packed, output, coordinates=parts, split=arm == SPLIT_ARM)
        objective.backward()
        nn.utils.clip_grad_norm_(network.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step <= 2 or step % 128 == 0:
            print('R31_PHYSICAL_DIRECTION_UPDATE', step, float(objective.detach()), flush=True)

    del cache
    with (root / FIT_FILE).open('xb') as stream:
        torch.save(network.state_dict(), stream)
    network.eval().requires_grad_(False)
    evidence = {}
    with torch.no_grad(), ThreadPoolExecutor(max_workers=6) as pool:
        for scene in VIEWS:
            parts = []
            for columns in batch(scene, held, pool):
                packed = unpack(columns)
                outputs, _ = estimate_fit(network, packed, coordinates=coordinates, controls=True)
                parts.append(measurements(aperture, packed, outputs).unflatten(0, (-1, views))[:, 0])
            combined = torch.cat(parts)
            if not combined.isfinite().all():
                raise ValueError('Nonfinite local physical direction measurements')
            evidence[scene] = dict(n=len(combined), mean=combined.mean(0).tolist())
    write(root / 'source-u-holdout.json', dict(metrics=METRICS, by_scene=evidence, target_reads=0))
    write(root / 'fit.json', dict(identity, status='SOURCE_FROZEN', physical_packets=panels.size, steps=STEPS,
                                heldout_packets=len(held), parameters=sum(p.numel() for p in network.parameters())))


def frozen_physical_direction(rt, contract):
    root = Path(rt['run_root'])
    identity = stamp(rt, contract)
    for name, expected in (('smoke.json', dict(identity, status='PASS')),
                           ('fit.json', dict(identity, status='SOURCE_FROZEN', steps=STEPS))):
        evidence = read(root / name)
        if any(evidence.get(key) != value for key, value in expected.items()):
            raise ValueError('Incomplete or incompatible source-U physical direction fit')
    previous = posterior_parent(rt, contract)
    network = direction_model(identity['transfer_arm'])
    network.load_state_dict(torch.load(root / FIT_FILE, map_location=DEVICE, weights_only=True))
    return FrozenConsensus(previous.parent, FrozenPhysicalHead(previous.head, network)).eval().requires_grad_(False)
