"""Fit conditional LoRa DURA moments from two simulator draws of source U IQ."""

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
from .w24_r31_consensus import packet_mse
from .w24_r31_consensus_fit import FrozenConsensus, nominal_parent
from .w24_r31_fixed_dose import redirect_edit
from .w24_r31_joint_moments import CROSSED_ARM, MOMENT_MODES, MOMENT_OBJECTIVE, MOMENT_STAGES, JointMoments, multiply
from .w24_r31_native_transfer_fit import example
from .w24_r31_paired_private_fit import draw_pair, pair_batches


FIT_FILE = 'r31-joint-moments.pt'
STEPS = 2048
FIT_BATCH = 4
METRICS = (*(f'{mode}_w24_mse' for mode in MOMENT_MODES), 'signal_block_mse', 'noise_block_mse',
           'redraw_response_block_mse', 'noise_gaussian_nll', 'residual_gaussian_nll')


def stamp(rt, contract):
    return dict(objective=MOMENT_OBJECTIVE, transfer_arm=rt['r31_native_transfer'], source_role='U_s',
                source_contract=contract['protocol'], nominal_parent=Path(rt['consensus_parent']).name,
                stages=MOMENT_STAGES, crossed=rt['r31_native_transfer'] == CROSSED_ARM,
                views_per_packet=2, seed=SEED, F_reads=0, TX_reads=0, V_reads=0, target_reads=0)


@torch.no_grad()
def prepare_views(example_fn, nominal_head, primary, reference, redraw):
    rows = []
    for observed in (primary, redraw):
        inputs, exact, feasible, _, scale = example_fn(observed, reference)
        nominal = nominal_head.details(*inputs)
        rows.append((*inputs, exact, feasible, nominal.edit, nominal.origin, scale))
    return tuple(torch.stack(waves, dim=1).cpu() for waves in zip(*rows, strict=True))


def unpack(columns):
    *inputs, exact, feasible, nominal, origin, scale = (column.flatten(0, 1).to(DEVICE) for column in columns)
    return inputs, exact, feasible, nominal, origin, scale


def redraw_difference(wave, scale):
    """Other draw subtracted on each observation's own physical amplitude scale."""
    paired = wave.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)
    other_scale = scale.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)
    return (wave - paired * (other_scale / scale)) * (2. ** -.5)


def block_mean(value):
    return value.flatten(1).mean(-1)


def gaussian_loss(error, covariance):
    lower, _ = torch.linalg.cholesky_ex(covariance)
    whitened = torch.linalg.solve_triangular(lower, error.unsqueeze(-1), upper=False)
    cost = .5 * whitened.squeeze(-1).square() + lower.diagonal(dim1=-2, dim2=-1).log()
    return block_mean(cost)


def losses(head, aperture, prepared, result, *, train):
    inputs, exact, feasible, nominal, origin, scale = prepared
    observed, _, base, old, radius, active = inputs
    outputs, stages, coordinates = result
    signal = exact - nominal
    noise = observed - (base + exact)
    signal_blocks, noise_blocks = (coordinates.analysis(wave) for wave in (signal, noise))
    signal_change, noise_change = (coordinates.analysis(redraw_difference(wave, scale)) for wave in (signal, noise))
    errors = tuple(packet_mse(aperture(edit - exact)) for edit in outputs)
    signal_power = block_mean(signal_blocks.square()).clamp_min(.03)
    response_power = block_mean(signal_change.square()).clamp_min(.03)
    paired_active = active & active.reshape(-1, 2).flip(1).flatten()
    costs = []
    for stage in stages:
        if head.crossed:
            leaked = multiply(stage.transfer, noise_blocks)
            response_error = signal_change - multiply(stage.transfer, noise_change)
        else:
            leaked, response_error = 0., signal_change
        signal_error = block_mean((stage.signal - signal_blocks).square())
        noise_error = block_mean((stage.noise - noise_blocks).square())
        response_error = block_mean(response_error.square())
        noise_likelihood = gaussian_loss(noise_blocks, stage.noise_covariance)
        residual_likelihood = gaussian_loss(signal_blocks - stage.mean - leaked, stage.residual_covariance)
        risk = .40 * signal_error / signal_power + .10 * (noise_likelihood + residual_likelihood)
        if head.crossed:
            risk = risk + .25 * paired_active * response_error / response_power
        costs.append(risk)
    metrics = torch.stack((*errors, signal_error, noise_error, response_error,
                           noise_likelihood, residual_likelihood), dim=-1)
    if not train:
        return metrics
    matched = redirect_edit(exact - origin, origin, nominal, base, old, radius, active)
    endpoint = tuple(packet_mse(aperture(edit - teacher)) for edit, teacher in
                     zip(outputs[1:], (matched, matched, feasible), strict=True))
    risk = (.2 * endpoint[0] + .4 * endpoint[1] + .4 * endpoint[2]) / errors[0].clamp_min(1e-5)
    risk = .6 * risk + .4 * (.35 * costs[0] + .65 * costs[-1])
    return (risk * active).sum() / active.sum().clamp_min(1.), metrics


def verify(prepared, result):
    inputs, exact, _, nominal, origin, scale = prepared
    observed, _, base, old, radius, active = inputs
    outputs, stages, coordinates = result
    torch.testing.assert_close(outputs[0], nominal, atol=0., rtol=0.)
    redraw_reference = redraw_difference(base + exact, scale)
    torch.testing.assert_close(redraw_reference, torch.zeros_like(redraw_reference), atol=2e-6, rtol=0.)
    dose = (nominal - origin).norm(dim=-1)
    for index, edit in enumerate(outputs[1:]):
        if not edit.isfinite().all() or torch.count_nonzero(edit[~active]):
            raise ValueError('Joint moment endpoint is nonfinite or bypass changed')
        if torch.any((old + edit).norm(dim=-1)[active] > radius[active] + 2e-5):
            raise ValueError('Joint moment endpoint exceeded original packet budget')
        torch.testing.assert_close(chirp_shape(edit, base), edit, atol=2e-6, rtol=1e-4)
        if index < 2:
            torch.testing.assert_close((edit - origin).norm(dim=-1), dose, atol=2e-5, rtol=5e-4)
    innovation = coordinates.analysis(observed - base - nominal)
    for stage in stages:
        torch.testing.assert_close(stage.signal + stage.noise, innovation, atol=4e-6, rtol=1e-5)


def fit(rt):
    root, source = (Path(rt[key]) for key in ('run_root', 'source_root'))
    contract = source_contract(source)
    data, receivers, ids, _ = source_role(source, contract, 'U_s')
    parent = nominal_parent(rt, contract)
    observer, threshold = exact_shape_parent(rt, contract)
    observer.eval().requires_grad_(False)
    dura = dura_model(Path(rt['dura_parent']), contract, DEVICE).eval().requires_grad_(False)
    aperture = parent.parent.aperture.aperture
    example_fn = partial(example, observer, dura, threshold, parent.parent)
    batch = partial(pair_batches, partial(prepare_views, example_fn, parent.head), data, ids, receivers)
    panels, held, _ = exact_panels(receivers, private=True)
    bind_redraw_simulator(rt['release_root'])
    identity = stamp(rt, contract)
    torch.manual_seed(SEED)
    head = JointMoments(crossed=identity['crossed']).to(DEVICE)

    with ThreadPoolExecutor(max_workers=6) as pool:
        index = panels[-1, 0]
        first, reference, second = draw_pair(VIEWS[-1], (ids[index], receivers[index], data[index]))
        if np.array_equal(first, second) or not np.isfinite(reference).all():
            raise ValueError('Source-U smoke requires distinct fixed-action redraws')
        prepared = unpack(next(batch(VIEWS[-1], panels[-1, :2], pool)))
        inputs, _, _, nominal, origin, _ = prepared
        with torch.no_grad():
            for rows in (slice(0, None, 2), slice(1, None, 2)):
                original = parent.head(*(value[rows].contiguous() for value in inputs))
                torch.testing.assert_close(original, nominal[rows], atol=0., rtol=0.)
        result = head(inputs, nominal, origin)
        verify(prepared, result)
        risk, metrics = losses(head, aperture, prepared, result, train=True)
        parameters = (head.mean[-1].weight, head.covariances.weight)
        if head.crossed:
            parameters = (*parameters, head.transfer.weight)
        gradients = torch.autograd.grad(risk, parameters)
        if (not inputs[-1].any() or not torch.isfinite(metrics).all() or not all(
                torch.isfinite(value).all() and torch.count_nonzero(value) for value in gradients)):
            raise ValueError('Source-U smoke needs finite metrics and gradients for every enabled mechanism')
        write(root / 'smoke.json', dict(identity, status='PASS', observations=len(nominal)))
        print('R31_JOINT_MOMENTS_REAL_CHECKPOINT_SMOKE PASS', flush=True)
        del prepared, result, risk, metrics, gradients

        cache = []
        for scene, rows in zip(VIEWS, panels, strict=True):
            cache.append(tuple(torch.cat(series) for series in zip(*batch(scene, rows, pool), strict=True)))
            print('R31_JOINT_MOMENTS_CACHE', scene, len(rows), flush=True)

    optimizer = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=1e-4)
    rng = np.random.default_rng(SEED + 187)
    for step in range(1, STEPS + 1):
        scene = cache[(step - 1) % len(cache)]
        rows = torch.tensor(rng.choice(len(scene[0]), FIT_BATCH, replace=False).tolist(), dtype=torch.long)
        prepared = unpack(tuple(column[rows] for column in scene))
        inputs, _, _, nominal, origin, _ = prepared
        optimizer.zero_grad(set_to_none=True)
        risk, _ = losses(head, aperture, prepared, head(inputs, nominal, origin), train=True)
        risk.backward()
        nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step <= 2 or step % 128 == 0:
            print('R31_JOINT_MOMENTS_UPDATE', step, float(risk.detach()), flush=True)

    del cache
    with (root / FIT_FILE).open('xb') as stream:
        torch.save(head.state_dict(), stream)
    head.eval().requires_grad_(False)
    evidence = {}
    with torch.no_grad(), ThreadPoolExecutor(max_workers=6) as pool:
        for scene in VIEWS:
            values = []
            for columns in batch(scene, held, pool):
                prepared = unpack(columns)
                inputs, _, _, nominal, origin, _ = prepared
                result = head(inputs, nominal, origin)
                metrics = losses(head, aperture, prepared, result, train=False).unflatten(0, (-1, 2))
                values.append(metrics[:, 0])
            combined = torch.cat(values)
            if not combined.isfinite().all():
                raise ValueError('Nonfinite source U holdout joint moment metrics')
            evidence[scene] = dict(n=len(combined), mean=combined.mean(0).tolist())
    write(root / 'source-u-holdout.json', dict(metrics=METRICS, by_scene=evidence, target_reads=0))
    write(root / 'fit.json', dict(identity, status='SOURCE_FROZEN', steps=STEPS, physical_packets=panels.size,
                                heldout_packets=len(held), parameters=sum(p.numel() for p in head.parameters())))


def frozen_moments(rt, contract):
    root = Path(rt['run_root'])
    identity = stamp(rt, contract)
    for filename, expected in (('smoke.json', dict(identity, status='PASS')),
                               ('fit.json', dict(identity, status='SOURCE_FROZEN', steps=STEPS))):
        evidence = read(root / filename)
        if any(evidence.get(key) != value for key, value in expected.items()):
            raise ValueError('Incomplete or incompatible source-U joint moments')
    head = JointMoments(crossed=identity['crossed']).to(DEVICE)
    head.load_state_dict(torch.load(root / FIT_FILE, map_location=DEVICE, weights_only=True))
    return FrozenConsensus(nominal_parent(rt, contract), head).eval().requires_grad_(False)
