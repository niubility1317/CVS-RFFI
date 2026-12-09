"""Fit the W24 residual inverse exclusively with source-U simulator pairs."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments.cric_dura_comparison.io import read, write
from .full_packet_views import source_role
from .w24_observation_anchor_run import DEVICE, SEED, VIEWS, bind_redraw_simulator, dura_model, exact_shape_parent, source_contract
from .w24_observation_exact_fit import exact_panels
from .w24_r31_aperture_writeback import ApertureMetric
from .w24_r31_consensus import packet_mse
from .w24_r31_consensus_fit import FrozenConsensus
from .w24_r31_delta_phase_fit import verify_geometry
from .w24_r31_direction_metric import Start, starting_state
from .w24_r31_direction_metric_fit import active_mean, alignment, posterior_parent
from .w24_r31_joint_moments_fit import redraw_difference
from .w24_r31_native_transfer_fit import example
from .w24_r31_paired_private_fit import pair_batches
from .w24_r31_visible_residual import VISIBLE_MODES, VISIBLE_NOISE_ARM, VisibleResidual, visible_readouts, visible_teacher


WEIGHTS = 'r31-visible-residual.pt'
STEPS = 2048
FIT_BATCH = 4
METRICS = (*(f'{mode}_w24_mse' for mode in (*VISIBLE_MODES, 'visible_teacher')),
           'r188_direction_cosine', 'full_direction_cosine', 'proposal_noise_w24_mse')


def stamp(rt, contract):
    arm = rt['r31_native_transfer']
    return dict(objective='r188_w24_visible_native_inverse_v1', transfer_arm=arm, exact_noise_proposal=arm == VISIBLE_NOISE_ARM,
                source_role='U_s', source_contract=contract['protocol'], seed=SEED, views_per_packet=2,
                posterior_parent=Path(rt['writeback_parent']).name, F_reads=0, TX_reads=0, V_reads=0, target_reads=0)


@torch.no_grad()
def prepare_views(example_fn, previous, metric, primary, reference, redraw):
    paired = []
    for raw in (primary, redraw):
        inputs, exact, _, _, scale = example_fn(raw, reference)
        nominal = previous.parent.head.details(*inputs)
        start = starting_state(previous.head, inputs, nominal.edit, nominal.origin)
        request, teacher = visible_teacher(metric, inputs, start.legacy, nominal.origin, exact)
        paired.append((*inputs, nominal.edit, nominal.origin, exact, scale, *start, request, teacher))
    return tuple(torch.stack(waves, dim=1).cpu() for waves in zip(*paired, strict=True))


def unpack(columns):
    *inputs, nominal, origin, exact, scale, first, legacy, carrier, sigma, request, teacher = (
        column.flatten(0, 1).to(DEVICE) for column in columns)
    return inputs, nominal, origin, exact, scale, Start(first, legacy, carrier, sigma), request, teacher


def train_loss(metric, packed, output, request, *, exact_noise_proposal):
    inputs, _, _, exact, scale, start, target_request, teacher = packed
    active = inputs[-1]
    floor = packet_mse(metric(teacher - start.legacy)).clamp_min(3e-5)
    error = output - teacher
    readout_error = packet_mse(metric(error)) / floor
    request_error = packet_mse(request - target_request) / packet_mse(target_request).clamp_min(1e-4)
    paired = active & active.reshape(-1, 2).flip(1).flatten()
    pair_error = packet_mse(metric(redraw_difference(error, scale))) / floor
    value = active_mean(.65 * readout_error + .25 * request_error, active) + .10 * active_mean(pair_error, paired)
    if exact_noise_proposal:
        # Before dose constraints, estimated noise is A(received - recovered) - request.
        # Comparing it with A(received - reference) cancels the shared received observation.
        noise_gap = metric(exact - start.legacy)
        noise_error = (request - noise_gap).flatten(1)
        noise_floor = packet_mse(noise_gap).clamp_min(1e-4)
        independent_error = packet_mse(redraw_difference(noise_error, scale)) / noise_floor
        value = value + .15 * active_mean(packet_mse(noise_error) / noise_floor, active)
        value = value + .10 * active_mean(independent_error, paired)
    return value


def measurements(metric, packed, outputs, request):
    _, _, origin, exact, _, start, _, teacher = packed
    mse = tuple(packet_mse(metric(edit - exact)) for edit in (*outputs, teacher))
    angles = tuple(alignment(edit - origin, teacher - origin) for edit in (outputs[1], outputs[2]))
    noise_error = packet_mse(request - metric(exact - start.legacy))
    return torch.stack((*mse, *angles, noise_error), dim=-1)


class FrozenVisibleResidual(nn.Module):
    def __init__(self, prior, network, metric):
        super().__init__()
        self.prior, self.network, self.metric = prior, network, metric

    def forward(self, inputs, nominal, origin):
        start = starting_state(self.prior, inputs, nominal, origin)
        outputs, _ = visible_readouts(self.network, self.metric, inputs, nominal, origin, start, all_outputs=True)
        return outputs, None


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
    criterion = partial(train_loss, metric, exact_noise_proposal=identity['exact_noise_proposal'])
    torch.manual_seed(SEED)
    network = VisibleResidual().to(DEVICE)

    def evaluate(packed, *, controls):
        inputs, nominal, origin, _, _, start, *_ = packed
        return visible_readouts(network, metric, inputs, nominal, origin, start, all_outputs=controls)

    with ThreadPoolExecutor(max_workers=6) as pool:
        packed = unpack(next(batch(VIEWS[-1], panels[-1, :2], pool)))
        inputs, nominal, _, exact, scale, start, target_request, teacher = packed
        outputs, request = evaluate(packed, controls=True)
        torch.testing.assert_close(outputs[0], nominal, atol=0., rtol=0.)
        for value in outputs[1:]:
            torch.testing.assert_close(value, start.legacy, atol=0., rtol=0.)
        clean_difference = redraw_difference(inputs[2] + exact, scale)
        torch.testing.assert_close(clean_difference, torch.zeros_like(clean_difference), atol=2e-6, rtol=0.)
        if not target_request.count_nonzero() or not redraw_difference(inputs[0], scale).count_nonzero():
            raise ValueError('Visible inverse smoke needs an active source teacher and independent observations')
        verify_geometry(packed, (*outputs[2:], teacher))
        gradient, = torch.autograd.grad(criterion(packed, outputs[2], request), network.field.direct.weight)
        if not gradient.isfinite().all() or not gradient.count_nonzero():
            raise ValueError('Visible inverse did not backpropagate through a real source packet')
        write(root / 'smoke.json', dict(identity, status='PASS'))
        print('R31_VISIBLE_INVERSE_REAL_CHECKPOINT_SMOKE PASS', flush=True)
        del packed, outputs, request, gradient
        cache = []
        for scene, rows in zip(VIEWS, panels, strict=True):
            cache.append(tuple(torch.cat(items) for items in zip(*batch(scene, rows, pool), strict=True)))
            print('R31_VISIBLE_INVERSE_CACHE', scene, len(rows), flush=True)

    optimizer = torch.optim.AdamW(network.parameters(), lr=2e-4, weight_decay=1e-4)
    rng = np.random.default_rng(SEED + 207)
    for step in range(1, STEPS + 1):
        scene = cache[(step - 1) % len(cache)]
        rows = torch.tensor(rng.choice(len(scene[0]), FIT_BATCH, replace=False).tolist(), dtype=torch.long)
        packed = unpack(tuple(value[rows] for value in scene))
        optimizer.zero_grad(set_to_none=True)
        output, request = evaluate(packed, controls=False)
        loss = criterion(packed, output, request)
        loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step <= 2 or step % 128 == 0:
            print('R31_VISIBLE_INVERSE_UPDATE', step, float(loss.detach()), flush=True)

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
                outputs, request = evaluate(packed, controls=True)
                verify_geometry(packed, outputs[2:])
                metrics.append(measurements(metric, packed, outputs, request).unflatten(0, (-1, 2))[:, 0])
            combined = torch.cat(metrics)
            if not combined.isfinite().all():
                raise ValueError('Nonfinite source-U visible inverse diagnostics')
            evidence[scene] = dict(n=len(combined), mean=combined.mean(0).tolist())
    write(root / 'source-u-holdout.json', dict(metrics=METRICS, by_scene=evidence, target_reads=0))
    write(root / 'fit.json', dict(identity, status='SOURCE_FROZEN', physical_packets=panels.size, steps=STEPS,
                                heldout_packets=len(held), parameters=sum(p.numel() for p in network.parameters())))


def frozen_visible_residual(rt, contract):
    root = Path(rt['run_root'])
    identity = stamp(rt, contract)
    for filename, expected in (('smoke.json', dict(identity, status='PASS')),
                               ('fit.json', dict(identity, status='SOURCE_FROZEN', steps=STEPS))):
        evidence = read(root / filename)
        if any(evidence.get(key) != value for key, value in expected.items()):
            raise ValueError('Incomplete or incompatible source-U residual inverse')
    previous = posterior_parent(rt, contract)
    network = VisibleResidual().to(DEVICE)
    network.load_state_dict(torch.load(root / WEIGHTS, map_location=DEVICE, weights_only=True))
    metric = ApertureMetric(previous.parent.parent.aperture)
    return FrozenConsensus(previous.parent, FrozenVisibleResidual(previous.head, network, metric)).eval().requires_grad_(False)
