"""Fit matched residual-direction heads on lawful simulator redraws of source U."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments.cric_dura_comparison.io import read, write
from .full_packet_views import source_role
from .w24_observation_anchor_run import (
    DEVICE, R31_TRANSFER_RUNS, SEED, SOURCE, VIEWS, bind_redraw_simulator, dura_model, exact_shape_parent, source_contract,
)
from .w24_observation_exact_fit import exact_panels
from .w24_observation_residual import chirp_shape
from .w24_r31_aperture_writeback import ApertureMetric
from .w24_r31_consensus import packet_mse
from .w24_r31_consensus_fit import FrozenConsensus
from .w24_r31_direction_metric import (
    DIRECTION_METRIC_MODES, DIRECTION_METRIC_OBJECTIVE, IQ_BLOCK, REPEAT_ARM, W24_BLOCKS,
    DirectionRefinement, Start, aperture_frame, repeat_metric, starting_state, wavelet_blocks, weighted_error,
)
from .w24_r31_fixed_dose import redirect_edit
from .w24_r31_joint_moments import CROSSED_ARM
from .w24_r31_joint_moments_fit import frozen_moments, redraw_difference
from .w24_r31_native_transfer_fit import example
from .w24_r31_paired_private_fit import draw_pair, pair_batches
from .w24_r31_wavelet import carrier_frame


FIT_FILE = 'r31-direction-metric.pt'
STEPS = 2048
FIT_BATCH = 4
METRICS = (*(f'{mode}_w24_mse' for mode in DIRECTION_METRIC_MODES),
           *(f'{mode}_weighted_w24_mse' for mode in DIRECTION_METRIC_MODES),
           'legacy_direction_cosine', 'learned_direction_cosine', 'paired_teacher_mse')


class RepeatMoments:
    """Center stable signal details within each source receiver and chirp."""

    def __init__(self, device):
        sites = (W24_BLOCKS, IQ_BLOCK)
        self.count = torch.zeros(len(SOURCE), device=device, dtype=torch.float64)
        self.sum = torch.zeros(len(SOURCE), 8, *sites, device=device, dtype=torch.float64)
        self.clean = torch.zeros(*sites, IQ_BLOCK, device=device, dtype=torch.float64)
        self.noise = torch.zeros_like(self.clean)

    def add(self, clean, noise, receiver):
        clean, noise = clean.double(), noise.double()
        self.count.index_add_(0, receiver, torch.ones_like(receiver, dtype=clean.dtype))
        self.sum.index_add_(0, receiver, clean)
        self.clean += torch.einsum('bcsi,bcsj->sij', clean, clean)
        self.noise += torch.einsum('bcsi,bcsj->sij', noise, noise)

    def build(self):
        if (self.count <= 1).any():
            raise ValueError('Repeated-view metric requires more than one source observation per receiver')
        scaled = self.sum / self.count.sqrt()[:, None, None, None]
        means = torch.einsum('rcsi,rcsj->sij', scaled, scaled)
        signal = (self.clean - means) / (8. * (self.count.sum() - len(self.count)))
        noise = self.noise / (8. * self.count.sum())
        value = repeat_metric(signal, noise).float()
        if not value.isfinite().all():
            raise ValueError('Nonfinite source repeated-view metric')
        return value, signal, noise


def posterior_parent(rt, contract):
    root = Path(rt['writeback_parent'])
    if root.name != R31_TRANSFER_RUNS[CROSSED_ARM]:
        raise ValueError('Direction refinement must use the registered frozen R188 source checkpoint')
    return frozen_moments(dict(rt, run_root=str(root), r31_native_transfer=CROSSED_ARM), contract)


def stamp(rt, contract):
    return dict(objective=DIRECTION_METRIC_OBJECTIVE, transfer_arm=rt['r31_native_transfer'], source_role='U_s',
                source_contract=contract['protocol'], posterior_parent=Path(rt['writeback_parent']).name,
                repeated_metric=rt['r31_native_transfer'] == REPEAT_ARM, views_per_packet=2, seed=SEED,
                F_reads=0, TX_reads=0, V_reads=0, target_reads=0)


class FrozenDirectionHead(nn.Module):
    def __init__(self, prior, refinement):
        super().__init__()
        self.prior, self.refinement = prior, refinement

    def forward(self, inputs, nominal, origin):
        start = starting_state(self.prior, inputs, nominal, origin)
        return self.refinement(inputs, nominal, origin, start), None


@torch.no_grad()
def prepare_views(example_fn, previous, metric, primary, reference, redraw):
    pairs = []
    for observed in (primary, redraw):
        inputs, exact, feasible, _, scale = example_fn(observed, reference)
        nominal = previous.parent.head.details(*inputs)
        start = starting_state(previous.head, inputs, nominal.edit, nominal.origin)
        legacy = redirect_edit(exact - nominal.origin, nominal.origin, nominal.edit, *inputs[2:])
        teacher = metric.project(exact, legacy, inputs, nominal.edit, nominal.origin, matched=True)
        clean = inputs[2] + exact
        carrier, _ = carrier_frame(clean, clean, previous.head.chirp)
        pairs.append((*inputs, exact, feasible, nominal.edit, nominal.origin, scale, *start, teacher,
                      aperture_frame(metric, carrier)))
    return tuple(torch.stack(waves, dim=1).cpu() for waves in zip(*pairs, strict=True))


def unpack(columns):
    values = tuple(column.flatten(0, 1).to(DEVICE) for column in columns)
    *inputs, exact, feasible, nominal, origin, scale, first, legacy, carrier, sigma, teacher, frame = values
    return inputs, exact, feasible, nominal, origin, scale, Start(first, legacy, carrier, sigma), teacher, frame


def active_mean(value, active):
    return (value * active).sum() / active.sum().clamp_min(1.)


def alignment(left, right):
    cosine = (left.conj() * right).real.sum(-1) / (left.norm(dim=-1) * right.norm(dim=-1)).clamp_min(1e-7)
    return cosine.clamp(-1., 1.)


def measurements(aperture, prepared, outputs, metric, *, weighted, train):
    inputs, exact, feasible, nominal, origin, scale, _, teacher, frame = prepared
    active = inputs[-1]
    _, legacy, matched, native = outputs
    teacher_error = aperture(matched - teacher)
    nominal_error = packet_mse(aperture(nominal - exact)).clamp_min(1e-5)
    pair_active = active & active.reshape(-1, 2).flip(1).flatten()
    discrepancy = aperture(redraw_difference(matched - teacher, scale))
    paired_error = packet_mse(discrepancy)
    learned_cosine = alignment(matched - origin, teacher - origin)
    if not train:
        errors = tuple(aperture(edit - exact) for edit in outputs)
        plain = tuple(packet_mse(wave) for wave in errors)
        detail = tuple(weighted_error(wave, frame, metric) for wave in errors)
        return torch.stack((*plain, *detail, alignment(legacy - origin, teacher - origin), learned_cosine,
                            paired_error), dim=-1)

    main_error = packet_mse(teacher_error)
    if weighted:
        main_error = .4 * main_error + .6 * weighted_error(teacher_error, frame, metric)
        paired_error = .4 * paired_error + .6 * weighted_error(discrepancy, frame, metric)
    native_error = packet_mse(aperture(native - feasible))
    cost = (.6 * main_error + .15 * native_error) / nominal_error + .25 * (1. - learned_cosine)
    return active_mean(cost, active) + .25 * active_mean(paired_error / nominal_error, pair_active)


def source_covariances(aperture, packed, scenes, receivers):
    moments = RepeatMoments(DEVICE)
    rx_index = {rx: index for index, rx in enumerate(SOURCE)}
    for columns, scene, scene_rx in zip(packed, scenes, receivers, strict=True):
        if scene == 'clean':
            continue
        for start in range(0, len(scene_rx), 12):
            rows = slice(start, start + 12)
            inputs, exact, _, _, _, scale, _, _, phase = unpack(tuple(value[rows] for value in columns))
            observed, _, base, *_ = inputs
            clean_reference = base + exact
            clean = aperture(clean_reference)
            noise = aperture(redraw_difference(observed - clean_reference, scale))
            norm = clean.abs().square().mean(dim=(-2, -1), keepdim=True).clamp_min(1e-8).sqrt()
            codes = torch.tensor([rx_index[name] for name in scene_rx[rows]], device=DEVICE).repeat_interleave(2)
            moments.add(wavelet_blocks(clean * phase / norm), wavelet_blocks(noise * phase / norm), codes)
    return moments.build()


def verify(prepared, outputs, *, initial):
    inputs, exact, _, nominal, origin, scale, start, teacher, _ = prepared
    _, _, base, old, radius, active = inputs
    if not active.any():
        raise ValueError('Smoke requires active real source-U corrections')
    torch.testing.assert_close(outputs[0], nominal, atol=0., rtol=0.)
    torch.testing.assert_close(outputs[1], start.legacy, atol=0., rtol=0.)
    if initial:
        torch.testing.assert_close(outputs[2], start.legacy, atol=2e-6, rtol=2e-5)
    disagreement = redraw_difference(base + exact, scale)
    torch.testing.assert_close(disagreement, torch.zeros_like(disagreement), atol=2e-6, rtol=0.)
    for edit in (*outputs[2:], teacher):
        if not edit.isfinite().all() or torch.count_nonzero(edit[~active]):
            raise ValueError('Direction endpoint is nonfinite or alters the bypass')
        if ((old + edit).norm(dim=-1)[active] > radius[active] + 2e-5).any():
            raise ValueError('Direction endpoint exceeded the original native budget')
        torch.testing.assert_close(chirp_shape(edit, base), edit, atol=2e-6, rtol=1e-4)
    dose = (nominal - origin).norm(dim=-1)
    for edit in (outputs[2], teacher):
        torch.testing.assert_close((edit - origin).norm(dim=-1), dose, atol=2e-5, rtol=5e-4)


def fit(rt):
    root, source = (Path(rt[key]) for key in ('run_root', 'source_root'))
    contract = source_contract(source)
    data, receivers, ids, _ = source_role(source, contract, 'U_s')
    previous = posterior_parent(rt, contract)
    observer, threshold = exact_shape_parent(rt, contract)
    observer.eval().requires_grad_(False)
    dura = dura_model(Path(rt['dura_parent']), contract, DEVICE).eval().requires_grad_(False)
    lift = previous.parent.parent.aperture
    aperture = lift.aperture
    writer = ApertureMetric(lift)
    example_fn = partial(example, observer, dura, threshold, previous.parent.parent)
    batch = partial(pair_batches, partial(prepare_views, example_fn, previous, writer), data, ids, receivers)
    panels, held, _ = exact_panels(receivers, private=True)
    bind_redraw_simulator(rt['release_root'])
    identity = stamp(rt, contract)
    weighted = identity['repeated_metric']
    torch.manual_seed(SEED)
    head = DirectionRefinement().to(DEVICE)

    with ThreadPoolExecutor(max_workers=6) as pool:
        index = panels[-1, 0]
        first, reference, second = draw_pair(VIEWS[-1], (ids[index], receivers[index], data[index]))
        if np.array_equal(first, second) or not np.isfinite(reference).all():
            raise ValueError('Expected two independent source-U noise draws of the same exact signal')
        prepared = unpack(next(batch(VIEWS[-1], panels[-1, :2], pool)))
        inputs, _, _, nominal, origin, _, posterior, _, _ = prepared
        result = head(inputs, nominal, origin, posterior)
        verify(prepared, result, initial=True)
        neutral = torch.eye(IQ_BLOCK, device=DEVICE).expand(W24_BLOCKS, -1, -1)
        cost = measurements(aperture, prepared, result, neutral, weighted=weighted, train=True)
        gradient, = torch.autograd.grad(cost, head.field.direct.weight)
        if not gradient.isfinite().all() or not gradient.count_nonzero():
            raise ValueError('Source-U smoke needs a finite nonzero direction gradient')
        write(root / 'smoke.json', dict(identity, status='PASS', observations=len(nominal)))
        print('R31_DIRECTION_METRIC_REAL_CHECKPOINT_SMOKE PASS', flush=True)
        del prepared, result, cost, gradient

        cache = []
        for scene, rows in zip(VIEWS, panels, strict=True):
            cache.append(tuple(torch.cat(items) for items in zip(*batch(scene, rows, pool), strict=True)))
            print('R31_DIRECTION_METRIC_CACHE', scene, len(rows), flush=True)

    with torch.no_grad():
        metric, clean_cov, noise_cov = source_covariances(aperture, cache, VIEWS, receivers[panels])
        eig = torch.linalg.eigvalsh(metric)
        ids_calib = sum(len(rows) for scene, rows in zip(VIEWS, panels, strict=True) if scene != 'clean')
        write(root / 'source-metric-summary.json', dict(blocks=len(metric), dimensions=IQ_BLOCK,
              physical_packets=ids_calib, min_eigenvalue=float(eig.min()), max_eigenvalue=float(eig.max()),
              mean_eigenvalue=float(eig.mean()), signal_variance=float(clean_cov.diagonal(dim1=-2, dim2=-1).mean()),
              noise_variance=float(noise_cov.diagonal(dim1=-2, dim2=-1).mean()), target_reads=0))
    del clean_cov, noise_cov, eig

    optimizer = torch.optim.AdamW(head.parameters(), lr=2e-4, weight_decay=1e-4)
    rng = np.random.default_rng(SEED + 191)
    for step in range(1, STEPS + 1):
        scene = cache[(step - 1) % len(cache)]
        rows = torch.tensor(rng.choice(len(scene[0]), FIT_BATCH, replace=False).tolist(), dtype=torch.long)
        prepared = unpack(tuple(column[rows] for column in scene))
        inputs, _, _, nominal, origin, _, posterior, _, _ = prepared
        optimizer.zero_grad(set_to_none=True)
        result = head(inputs, nominal, origin, posterior)
        cost = measurements(aperture, prepared, result, metric, weighted=weighted, train=True)
        cost.backward()
        nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step <= 2 or step % 128 == 0:
            print('R31_DIRECTION_METRIC_UPDATE', step, float(cost.detach()), flush=True)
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
                inputs, _, _, nominal, origin, _, posterior, _, _ = prepared
                result = head(inputs, nominal, origin, posterior)
                metrics = measurements(aperture, prepared, result, metric, weighted=weighted, train=False)
                values.append(metrics.unflatten(0, (-1, 2))[:, 0])
            combined = torch.cat(values)
            if not combined.isfinite().all():
                raise ValueError('Nonfinite held-out direction metrics')
            evidence[scene] = dict(n=len(combined), mean=combined.mean(0).tolist())
    write(root / 'source-u-holdout.json', dict(metrics=METRICS, by_scene=evidence, target_reads=0))
    write(root / 'fit.json', dict(identity, status='SOURCE_FROZEN', physical_packets=panels.size, steps=STEPS,
                                heldout_packets=len(held), parameters=sum(p.numel() for p in head.parameters())))


def frozen_refinement(rt, contract):
    root = Path(rt['run_root'])
    identity = stamp(rt, contract)
    for filename, expected in (('smoke.json', dict(identity, status='PASS')),
                               ('fit.json', dict(identity, status='SOURCE_FROZEN', steps=STEPS))):
        evidence = read(root / filename)
        if any(evidence.get(key) != value for key, value in expected.items()):
            raise ValueError('Incomplete or incompatible source-U direction fit')
    previous = posterior_parent(rt, contract)
    head = DirectionRefinement().to(DEVICE)
    head.load_state_dict(torch.load(root / FIT_FILE, map_location=DEVICE, weights_only=True))
    return FrozenConsensus(previous.parent, FrozenDirectionHead(previous.head, head)).eval().requires_grad_(False)
