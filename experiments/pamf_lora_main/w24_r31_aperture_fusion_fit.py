"""Supervise joint native/W24 writeback using the exact feasible source endpoint."""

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
from .w24_r31_aperture_fusion import (
    FUSION_MODES, SIGNATURE_ARM, WRITEBACK_STEPS, ApertureFusion, aperture_axis, readouts, signature_error,
)
from .w24_r31_aperture_writeback import ApertureMetric
from .w24_r31_consensus import packet_mse
from .w24_r31_consensus_fit import FrozenConsensus
from .w24_r31_direction_metric import Start, starting_state
from .w24_r31_direction_metric_fit import active_mean, alignment, posterior_parent
from .w24_r31_direction_ranking import RANKING_RUNS, RANKING_WEIGHT, TILE_ARM, aperture_probes, match, preference_loss, ranked_outputs
from .w24_r31_joint_moments_fit import redraw_difference
from .w24_r31_native_transfer_fit import example
from .w24_r31_paired_private_fit import draw_pair, pair_batches


WEIGHTS = 'r31-aperture-fusion.pt'
STEPS = 2048
FIT_BATCH = 3
METRICS = (*(f'{mode}_w24_mse' for mode in (*FUSION_MODES, 'teacher')),
           *(f'{mode}_direction_cosine' for mode in ('r188', 'native', 'joint')), 'joint_dose_ratio')
PREFERENCE_METRICS = ('r188_packet_agreement', 'joint_packet_agreement', 'r188_tile_agreement', 'joint_tile_agreement')


def stamp(rt, contract):
    arm = rt['r31_native_transfer']
    objective = 'r188_same_dose_direction_ranking_v1' if arm in RANKING_RUNS else 'r188_native_and_w24_projected_full_budget_v1'
    return dict(objective=objective, transfer_arm=arm,
                rf_signature=arm == SIGNATURE_ARM, source_role='U_s', source_contract=contract['protocol'],
                posterior_parent=Path(rt['writeback_parent']).name, seed=SEED, views_per_packet=2,
                projection_steps=WRITEBACK_STEPS, F_reads=0, TX_reads=0, V_reads=0, target_reads=0)


@torch.no_grad()
def prepare_views(example_fn, previous, metric, primary, reference, redraw, *, ranking=False):
    paired = []
    for raw in (primary, redraw):
        inputs, exact, feasible, _, scale = example_fn(raw, reference)
        nominal = previous.parent.head.details(*inputs)
        start = starting_state(previous.head, inputs, nominal.edit, nominal.origin)
        initial = match(exact, nominal.origin, start.legacy, inputs) if ranking else feasible
        teacher = metric.project(exact, initial, inputs, nominal.edit, nominal.origin, matched=ranking)
        probes = aperture_probes(metric, inputs, nominal.origin, start.legacy, teacher) if ranking else ()
        paired.append((*inputs, nominal.edit, nominal.origin, exact, scale, *start, teacher, *probes))
    return tuple(torch.stack(value, dim=1).cpu() for value in zip(*paired, strict=True))


def unpack(columns):
    *inputs, nominal, origin, exact, scale, first, legacy, carrier, sigma, teacher = (
        column.flatten(0, 1).to(DEVICE) for column in columns)
    return inputs, nominal, origin, exact, scale, Start(first, legacy, carrier, sigma), teacher


class FrozenApertureFusion(nn.Module):
    def __init__(self, prior, network, metric, *, ranking=False):
        super().__init__()
        self.prior, self.network, self.metric = prior, network, metric
        self.ranking = ranking

    def forward(self, inputs, nominal, origin):
        start = starting_state(self.prior, inputs, nominal, origin)
        proposals = self.network.proposals(self.metric, inputs, nominal, origin, start)
        outputs = readouts(self.metric, inputs, nominal, start, *proposals)
        return (ranked_outputs(inputs, origin, outputs) if self.ranking else outputs), None


def loss(metric, packed, proposals, joint, *, signature):
    inputs, _, _, exact, scale, start, teacher = packed
    active = inputs[-1]
    base = inputs[2]
    target = teacher - start.legacy
    wave_target = metric(target)
    native_floor = packet_mse(target).clamp_min(3e-5)
    visible_floor = packet_mse(wave_target).clamp_min(3e-5)
    error = joint - teacher
    native = packet_mse(error) / native_floor
    visible = packet_mse(metric(error)) / visible_floor
    branch = .5 * (packet_mse(proposals[0] - target) / native_floor +
                   packet_mse(proposals[1] - wave_target) / visible_floor)
    paired = active & active.reshape(-1, 2).flip(1).flatten()
    redraw = packet_mse(metric(redraw_difference(error, scale))) / visible_floor
    cost = active_mean(.30 * native + .45 * visible + .15 * branch, active) + .10 * active_mean(redraw, paired)
    if signature:
        axis = aperture_axis(metric, start.carrier).conj()
        reference = metric(base + exact) * axis
        observed_signature_error = signature_error(metric(base + joint) * axis, reference)
        legacy_signature_error = signature_error(metric(base + start.legacy) * axis, reference).clamp_min(.002)
        cost = cost + .25 * active_mean(observed_signature_error / legacy_signature_error, active)
    return cost


def verify(packed, outputs, *, ranking=False):
    inputs, nominal, origin, exact, scale, start, teacher = packed
    _, _, base, old, radius, active = inputs
    if not active.any():
        raise ValueError('Fusion smoke needs an active real source packet')
    torch.testing.assert_close(outputs[0], nominal, atol=0., rtol=0.)
    torch.testing.assert_close(outputs[1], start.legacy, atol=0., rtol=0.)
    torch.testing.assert_close(outputs[3], start.legacy, atol=0., rtol=0.)
    shared = redraw_difference(base + exact, scale)
    torch.testing.assert_close(shared, torch.zeros_like(shared), atol=2e-6, rtol=0.)
    for candidate in (*outputs[2:], teacher):
        if (not candidate.isfinite().all() or candidate[~active].count_nonzero()
                or ((old + candidate).norm(dim=-1)[active] > radius[active] + 3e-5).any()):
            raise ValueError('Fusion exceeded the native budget or failed the bypass')
        torch.testing.assert_close(chirp_shape(candidate, base), candidate, atol=2e-6, rtol=2e-4)
    if not (teacher - start.legacy).abs().any():
        raise ValueError('Expected a real native-budget teacher correction')
    if ranking:
        dose = (start.legacy - origin).norm(dim=-1)
        for candidate in (*outputs[2:], teacher):
            torch.testing.assert_close((candidate - origin).norm(dim=-1), dose, atol=4e-5, rtol=5e-4)


def measurements(metric, packed, outputs):
    _, nominal, origin, exact, _, start, teacher = packed
    visible = tuple(packet_mse(metric(edit - exact)) for edit in (*outputs, teacher))
    direction = tuple(alignment(edit - origin, teacher - origin) for edit in outputs[1:4])
    dose = (outputs[3] - origin).norm(dim=-1) / (nominal - origin).norm(dim=-1).clamp_min(1e-6)
    return torch.stack((*visible, *direction, dose), dim=-1)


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
    panels, held, _ = exact_panels(receivers, private=True)
    bind_redraw_simulator(rt['release_root'])
    identity = stamp(rt, contract)
    arm = identity['transfer_arm']
    ranking = arm in RANKING_RUNS
    batch = partial(pair_batches, partial(prepare_views, example_fn, previous, metric, ranking=ranking), data, ids, receivers)
    torch.manual_seed(SEED)
    network = ApertureFusion().to(DEVICE)

    def unpack_batch(columns):
        if ranking:
            return unpack(columns[:-2]), tuple(column.flatten(0, 1).to(DEVICE) for column in columns[-2:])
        return unpack(columns), ()

    def evaluate(packed):
        inputs, nominal, origin, _, _, start, _ = packed
        proposals = network.proposals(metric, inputs, nominal, origin, start)
        outputs = readouts(metric, inputs, nominal, start, *proposals)
        return (ranked_outputs(inputs, origin, outputs) if ranking else outputs), proposals

    def criterion(packed, proposals, joint, probes):
        cost = loss(metric, packed, proposals, joint, signature=identity['rf_signature'])
        if ranking:
            error, _ = preference_loss(metric(joint), metric(packed[3]), *probes, local=arm == TILE_ARM)
            cost = cost + RANKING_WEIGHT * active_mean(error, packed[0][-1])
        return cost

    with ThreadPoolExecutor(max_workers=6) as pool:
        index = panels[-1, 0]
        observed, exact, redraw = draw_pair(VIEWS[-1], (ids[index], receivers[index], data[index]))
        if np.array_equal(observed, redraw) or not np.isfinite(exact).all():
            raise ValueError('Expected independent source noise and a finite exact reference')
        packed, probes = unpack_batch(next(batch(VIEWS[-1], panels[-1, :2], pool)))
        outputs, proposals = evaluate(packed)
        verify(packed, outputs, ranking=ranking)
        if ranking and (not probes[0].isfinite().all() or not probes[0].abs().any()):
            raise ValueError('Ranking smoke requires actual signed W24 direction comparisons')
        cost = criterion(packed, proposals, outputs[3], probes)
        gradients = torch.autograd.grad(cost, (network.native.field.direct.weight, network.aperture.direct.weight))
        if any(not value.isfinite().all() or not value.count_nonzero() for value in gradients):
            raise ValueError('The joint native and W24 loss must train both proposal heads')
        write(root / 'smoke.json', dict(identity, status='PASS'))
        print('R31_APERTURE_FUSION_REAL_CHECKPOINT_SMOKE PASS', flush=True)
        del packed, outputs, proposals, cost, gradients, probes
        cache = []
        for scene, rows in zip(VIEWS, panels, strict=True):
            cache.append(tuple(torch.cat(items) for items in zip(*batch(scene, rows, pool), strict=True)))
            print('R31_APERTURE_FUSION_CACHE', scene, len(rows), flush=True)

    optimizer = torch.optim.AdamW(network.parameters(), lr=2e-4, weight_decay=1e-4)
    rng = np.random.default_rng(SEED + 200)
    for step in range(1, STEPS + 1):
        scene = cache[(step - 1) % len(cache)]
        rows = torch.tensor(rng.choice(len(scene[0]), FIT_BATCH, replace=False).tolist(), dtype=torch.long)
        packed, probes = unpack_batch(tuple(value[rows] for value in scene))
        optimizer.zero_grad(set_to_none=True)
        outputs, proposals = evaluate(packed)
        value = criterion(packed, proposals, outputs[3], probes)
        value.backward()
        nn.utils.clip_grad_norm_(network.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step <= 2 or step % 128 == 0:
            print('R31_APERTURE_FUSION_UPDATE', step, float(value.detach()), flush=True)

    del cache
    with (root / WEIGHTS).open('xb') as stream:
        torch.save(network.state_dict(), stream)
    network.eval().requires_grad_(False)
    evidence = {}
    with torch.no_grad(), ThreadPoolExecutor(max_workers=6) as pool:
        for scene in VIEWS:
            metrics = []
            for columns in batch(scene, held, pool):
                packed, probes = unpack_batch(columns)
                outputs, _ = evaluate(packed)
                diagnostics = measurements(metric, packed, outputs)
                if ranking:
                    exact = metric(packed[3])
                    readout_w24 = tuple(metric(outputs[index]) for index in (1, 3))
                    preferences = tuple(preference_loss(estimate, exact, *probes, local=local)[1]
                                        for local in (False, True) for estimate in readout_w24)
                    diagnostics = torch.cat((diagnostics, torch.stack(preferences, dim=-1)), dim=-1)
                metrics.append(diagnostics.unflatten(0, (-1, 2))[:, 0])
            combined = torch.cat(metrics)
            if not combined.isfinite().all():
                raise ValueError('Nonfinite source-U aperture fusion metrics')
            evidence[scene] = dict(n=len(combined), mean=combined.mean(0).tolist())
    write(root / 'source-u-holdout.json', dict(metrics=(*METRICS, *PREFERENCE_METRICS) if ranking else METRICS,
                                                by_scene=evidence, target_reads=0))
    write(root / 'fit.json', dict(identity, status='SOURCE_FROZEN', physical_packets=panels.size, steps=STEPS,
                                heldout_packets=len(held), parameters=sum(p.numel() for p in network.parameters())))


def frozen_fusion(rt, contract):
    root = Path(rt['run_root'])
    identity = stamp(rt, contract)
    for filename, expected in (('smoke.json', dict(identity, status='PASS')),
                               ('fit.json', dict(identity, status='SOURCE_FROZEN', steps=STEPS))):
        evidence = read(root / filename)
        if any(evidence.get(key) != value for key, value in expected.items()):
            raise ValueError('Incomplete or incompatible source-U fusion fit')
    previous = posterior_parent(rt, contract)
    network = ApertureFusion().to(DEVICE)
    network.load_state_dict(torch.load(root / WEIGHTS, map_location=DEVICE, weights_only=True))
    metric = ApertureMetric(previous.parent.parent.aperture)
    head = FrozenApertureFusion(previous.head, network, metric, ranking=identity['transfer_arm'] in RANKING_RUNS)
    return FrozenConsensus(previous.parent, head).eval().requires_grad_(False)
