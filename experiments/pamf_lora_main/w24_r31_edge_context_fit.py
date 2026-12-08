"""Fit an edge update on lawful source-U observations with exact simulated targets."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments.cric_dura_comparison.io import read, write
from .full_packet_views import source_role
from .w24_observation_anchor_run import (
    BATCH, DEVICE, R31_PAIRED_PRIVATE_RUN, SEED, VIEWS, as_iq, bind_redraw_simulator, components,
    dura_model, exact_shape_parent, source_contract,
)
from .w24_observation_exact_fit import PRIVATE_PANEL_SEED, exact_panels
from .w24_r31_direction_dose_fit import FIT_FILE, NAMESPACE, STEPS, frozen_direction_dose
from .w24_r31_edge_context import EDGE, EdgeGeometry, EdgeHead, energy, packet, windows
from .w24_r31_paired_private_fit import draw_pair, pair_batches
from .w24_r31_residual_split_fit import r31_terms


OBJECTIVE = 'r104_center_null_edge_context_v1'
DIRECT_ARM = 'edge_context_direct'
CALIBRATED_ARMS = ('edge_context_calibrated', DIRECT_ARM)
CALIBRATED_OBJECTIVE = 'r104_center_null_edge_signed_dose_v1'
METRICS = ('parent_edge_mse', 'edge_mse', 'edge_mse_oracle', 'direction_cosine',
           'native_update_rms', 'w24_center_change_rms')


def load_parent(rt, contract):
    parent_root = Path(rt['edge_parent_root'])
    if parent_root.name != R31_PAIRED_PRIVATE_RUN:
        raise ValueError('Unexpected frozen R104 parent')
    parent_rt = dict(rt, run_root=str(parent_root), r31_direction_dose=True, r31_native_evidence=False,
                     r31_packet_direction=True, r31_native_budget=True, r31_split_direction=True,
                     r31_paired_private=True)
    return frozen_direction_dose(parent_rt, contract)


class FrozenEdgeContext(nn.Module):
    def __init__(self, parent, geometry, head):
        super().__init__()
        self.parent, self.geometry, self.head = parent, geometry, head

    def forward(self, *terms):
        controls = self.parent(*terms)
        base = controls[-2]
        edit = self.head(self.geometry, *self.geometry.inputs(terms, base))
        return (*controls, base + packet(edit))


@torch.no_grad()
def examples(dura, observer, threshold, parent, geometry, primary, exact, redraw):
    results = []
    for raw in (primary, redraw):
        terms, scale = r31_terms(dura, observer, threshold, raw)
        base = parent(*terms)[-2]
        inputs = geometry.inputs(terms, base)
        target = windows(exact / scale - base)
        teacher = geometry.apply(geometry.encode(target), *inputs[3:])
        results.append(tuple(value.cpu() for value in (*inputs, target, teacher)))
    return tuple(torch.stack((first, second), dim=1) for first, second in zip(*results, strict=True))


def on_device(columns):
    *inputs, target, teacher = (column.flatten(0, 1).to(DEVICE) for column in columns)
    return inputs, target, teacher


def direction(actual, teacher):
    axes = (-3, -2, -1)
    norm = ((energy(actual, axes) + 1e-10) * (energy(teacher, axes) + 1e-10)).sqrt()
    return (actual.conj() * teacher).real.sum(dim=axes) / norm


def loss(actual, target, teacher, sigma, active, *, calibrated=False):
    dimensions = (-3, -2, -1)
    edge = energy((actual - target)[..., :EDGE], dimensions) / (16 * EDGE)
    fit = torch.log1p(edge / sigma.square())
    if calibrated:
        # Regress the realized complex edit, so an arbitrarily small vector with
        # the right orientation does not satisfy the additional supervision.
        teacher_power = teacher.abs().square().mean(dim=dimensions)
        residual_power = (actual - teacher).abs().square().mean(dim=dimensions)
        auxiliary = torch.log1p(residual_power / (teacher_power + .02 * sigma.square()))
    else:
        valid_direction = energy(teacher, dimensions) > 1e-10
        auxiliary = .2 * (1. - direction(actual, teacher)) * valid_direction
    return ((fit + auxiliary) * active).sum() / active.sum().clamp_min(1)


def center(aperture, edit):
    return (edit[..., aperture.indices] * aperture.taps).sum(-1)


@torch.no_grad()
def diagnostic(geometry, aperture, head, columns):
    inputs, target, teacher = on_device(tuple(column[:, :1] for column in columns))
    actual = head(geometry, *inputs)
    before, after, oracle = (error[..., :EDGE].abs().square().mean(dim=(-3, -2, -1))
                             for error in (target, target - actual, target - teacher))
    native = packet(actual)
    center_change = center(aperture, native)
    return torch.stack((before, after, oracle, direction(actual, teacher),
                        native.abs().square().mean(-1).sqrt(),
                        center_change.abs().square().mean(dim=(-2, -1)).sqrt()), dim=-1).cpu()


def smoke(rt, geometry, dura, observer, threshold, parent, head, raw, exact, *, calibrated):
    terms, scale = r31_terms(dura, observer, threshold, raw)
    base = parent(*terms)[-2]
    inputs = geometry.inputs(terms, base)
    target = windows(exact / scale - base)
    teacher = geometry.apply(geometry.encode(target), *inputs[3:])
    edit = head(geometry, *inputs)
    value = loss(edit, target, teacher, inputs[2], inputs[-1], calibrated=calibrated)
    grad, = torch.autograd.grad(value, head.output.weight)
    silent = head(geometry, *inputs[:-1], torch.zeros_like(inputs[-1]))
    native = packet(edit)
    # Validate the actual readout change, using normalized raw IQ and the frozen parent.
    changed = base + native
    center_error = (center(parent.aperture, changed) - center(parent.aperture, base)).abs().max()
    budget_error = ((changed - terms[2]).norm(dim=-1) - .5 * terms[3].norm(dim=-1)).max()
    preserve_center = rt['r31_edge_context'] != DIRECT_ARM
    if (silent.any() or not edit.abs().any() or not grad.isfinite().all() or not grad.abs().any()
            or not center_error.isfinite() or (preserve_center and center_error > 2e-6)
            or (not preserve_center and edit[..., EDGE:].any())
            or not budget_error.isfinite() or budget_error > 2e-5):
        raise ValueError('Edge head violated the gradient, bypass, edit support or native budget check')
    write(Path(rt['run_root']) / 'smoke.json', dict(status='PASS', source_role='U_s', edge_arm=rt['r31_edge_context'],
          fixed_noise_redraw=True, native_budget=True, center_null=preserve_center, bypass=True, gradient=True,
          max_center_change=float(center_error), budget_excess=float(budget_error), F_reads=0, target_reads=0))
    print('R31_EDGE_CONTEXT_SMOKE PASS', rt['r31_edge_context'], flush=True)


def fit(rt):
    root, source = (Path(rt[key]) for key in ('run_root', 'source_root'))
    arm = rt['r31_edge_context']
    calibrated = arm in CALIBRATED_ARMS
    contract = source_contract(source)
    data, receivers, ids, _ = source_role(source, contract, 'U_s')
    observer, threshold = exact_shape_parent(rt, contract)
    observer.requires_grad_(False)
    dura = dura_model(Path(rt['dura_parent']), contract, DEVICE).eval().requires_grad_(False)
    parent = load_parent(rt, contract)
    geometry = EdgeGeometry(parent.aperture, preserve_center=arm != DIRECT_ARM).to(DEVICE)
    panels, heldout, _ = exact_panels(receivers, private=True)
    index = panels[-1, 0]
    smoke_packet = (ids[index], receivers[index], data[index])
    legacy = components(NAMESPACE, VIEWS[-1], smoke_packet)
    bind_redraw_simulator(rt['release_root'])
    raw_a, exact, raw_b = draw_pair(VIEWS[-1], smoke_packet)
    if not np.array_equal(legacy[0], raw_a) or not np.array_equal(legacy[1], exact) or np.array_equal(raw_a, raw_b):
        raise ValueError('Same-action redraw did not preserve the source primary and exact observations')
    torch.manual_seed(SEED)
    head = EdgeHead(context=arm != 'edge_only').to(DEVICE)
    build = partial(examples, dura, observer, threshold, parent, geometry)
    batches = partial(pair_batches, build, data, ids, receivers)
    with ThreadPoolExecutor(max_workers=6) as pool:
        raw = list(pool.map(partial(draw_pair, VIEWS[-1]), ((ids[i], receivers[i], data[i]) for i in panels[-1, :BATCH])))
        primary, references, _ = (as_iq(np.stack(column)) for column in zip(*raw, strict=True))
        smoke(rt, geometry, dura, observer, threshold, parent, head, primary, references, calibrated=calibrated)
        cache = []
        for scene, rows in zip(VIEWS, panels, strict=True):
            cache.append(tuple(torch.cat(column) for column in zip(*batches(scene, rows, pool), strict=True)))
            print('R31_EDGE_CONTEXT_CACHE', scene, len(rows), flush=True)

    rng = np.random.default_rng(PRIVATE_PANEL_SEED + 94)
    optimizer = torch.optim.AdamW(head.parameters(), lr=2e-4, weight_decay=1e-4)
    for step in range(1, STEPS + 1):
        columns = cache[(step - 1) % len(VIEWS)]
        index = torch.tensor(rng.choice(len(columns[0]), BATCH, replace=False).tolist(), dtype=torch.long)
        inputs, target, teacher = on_device(tuple(column[index] for column in columns))
        optimizer.zero_grad(set_to_none=True)
        value = loss(head(geometry, *inputs), target, teacher, inputs[2], inputs[-1], calibrated=calibrated)
        value.backward()
        nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step <= 2 or step % 512 == 0:
            print('R31_EDGE_CONTEXT_UPDATE', step, float(value.detach()), flush=True)
    del cache
    with (root / FIT_FILE).open('xb') as stream:
        torch.save(head.state_dict(), stream)
    head.eval().requires_grad_(False)
    evidence = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for scene in (VIEWS[0], VIEWS[1], VIEWS[-1]):
            rows = torch.cat([diagnostic(geometry, parent.aperture, head, columns) for columns in batches(scene, heldout, pool)])
            if not rows.isfinite().all():
                raise ValueError('Nonfinite source-U edge measurements')
            evidence[scene] = dict(n=len(rows), mean=rows.mean(0).tolist())
    write(root / 'source-u-holdout.json', dict(metrics=list(METRICS), arm=arm, by_scene=evidence, target_reads=0))
    write(root / 'fit.json', dict(status='SOURCE_FROZEN',
          objective=CALIBRATED_OBJECTIVE if calibrated else OBJECTIVE, source_role='U_s',
          source_contract=contract['protocol'], parent=R31_PAIRED_PRIVATE_RUN, edge_arm=arm, seed=SEED, steps=STEPS,
          physical_packets=panels.size, heldout_packets=len(heldout), views_per_packet=2,
          parameters=sum(p.numel() for p in head.parameters()), F_reads=0, TX_reads=0, V_reads=0, target_reads=0))


def frozen_edge(rt, contract):
    root = Path(rt['run_root'])
    arm = rt['r31_edge_context']
    stamp, smoke_evidence = (read(root / name) for name in ('fit.json', 'smoke.json'))
    objective = CALIBRATED_OBJECTIVE if arm in CALIBRATED_ARMS else OBJECTIVE
    expected = dict(status='SOURCE_FROZEN', objective=objective, source_role='U_s', source_contract=contract['protocol'],
                    parent=R31_PAIRED_PRIVATE_RUN, edge_arm=arm, seed=SEED, steps=STEPS, views_per_packet=2,
                    F_reads=0, TX_reads=0, V_reads=0, target_reads=0)
    if (any(stamp[key] != value for key, value in expected.items()) or smoke_evidence['status'] != 'PASS'
            or smoke_evidence['edge_arm'] != arm or smoke_evidence['center_null'] != (arm != DIRECT_ARM)):
        raise ValueError('Incomplete or incompatible W24 edge fit')
    parent = load_parent(rt, contract)
    geometry = EdgeGeometry(parent.aperture, preserve_center=arm != DIRECT_ARM).to(DEVICE)
    head = EdgeHead(context=arm != 'edge_only').to(DEVICE)
    head.load_state_dict(torch.load(root / FIT_FILE, map_location=DEVICE, weights_only=True))
    return FrozenEdgeContext(parent, geometry, head).eval().requires_grad_(False)
