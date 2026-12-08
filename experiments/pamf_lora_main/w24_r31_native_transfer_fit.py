"""Train a native IQ transfer using exact source-only practical noise realizations."""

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
from .w24_r31_aperture_complement import CENTER, packet_norm
from .w24_r31_direction_dose_fit import FIT_FILE, NAMESPACE, STEPS
from .w24_r31_edge_context_fit import load_parent
from .w24_r31_native_transfer import PROPOSALS, NativeTransfer, native_budget, realize_edit
from .w24_r31_paired_private_fit import draw_pair, pair_batches
from .w24_r31_residual_split_fit import r31_terms
from .w24_r31_structure import STRUCTURE_ARMS, STRUCTURE_METRICS, relative_structure_loss, structure_error


OBJECTIVE = 'r104_native_signed_innovation_transfer_v1'
STRUCTURE_OBJECTIVE = 'r104_native_structure_transfer_v1'
ENDPOINT_ARM = 'native_exact_endpoint'
ENDPOINT_OBJECTIVE = 'r104_native_exact_endpoint_v1'
METRICS = ('parent_w24_mse', 'w24_mse', 'teacher_w24_mse', 'transfer_alignment',
           'native_update_rms', 'teacher_update_rms', 'w24_center_change_rms', 'w24_edge_change_rms')


class FrozenNativeTransfer(nn.Module):
    def __init__(self, parent, head):
        super().__init__()
        self.parent, self.head = parent, head

    def forward(self, *terms):
        observed, _, anchor, removed, active = terms
        controls = self.parent(*terms)
        base = controls[-2]
        old, radius = native_budget(base, anchor, removed)
        update = self.head(observed, anchor, base, old, radius, active)
        return (*controls, base + update)


@torch.no_grad()
def example(observer, dura, threshold, parent, raw, exact):
    terms, scale = r31_terms(dura, observer, threshold, raw)
    observed, _, anchor, removed, active = terms
    base = parent(*terms)[-2]
    old, radius = native_budget(base, anchor, removed)
    inputs = (observed, anchor, base, old, radius, active)
    target = exact / scale - base
    teacher = realize_edit(target, base, old, radius, active)
    return inputs, target, teacher, removed


@torch.no_grad()
def examples(observer, dura, threshold, parent, primary, exact, redraw):
    split = []
    for raw in (primary, redraw):
        inputs, target, teacher, _ = example(observer, dura, threshold, parent, raw, exact)
        split.append(tuple(value.cpu() for value in (*inputs, target, teacher)))
    return tuple(torch.stack((first, second), dim=1) for first, second in zip(*split, strict=True))


def on_device(columns):
    *inputs, target, teacher = (column.flatten(0, 1).to(DEVICE) for column in columns)
    return inputs, target, teacher


def power(wave):
    return wave.abs().square().flatten(1).mean(-1)


def transfer_head(arm):
    open_head = arm in ('native_open', ENDPOINT_ARM) or arm in STRUCTURE_ARMS
    return NativeTransfer(with_peer=arm == 'native_peer', free_residual=open_head).to(DEVICE)


def fit_objective(arm):
    if arm == ENDPOINT_ARM:
        return ENDPOINT_OBJECTIVE
    return STRUCTURE_OBJECTIVE if arm in STRUCTURE_ARMS else OBJECTIVE


def loss(aperture, update, target, teacher, active, *, base=None, structure=None, endpoint=False):
    teacher_error = torch.log1p(power(update - teacher) / power(teacher).clamp_min(1e-4))
    combined = .5 * teacher_error
    if not endpoint:
        visible_update = aperture.aperture(update)
        visible_target = aperture.aperture(target)
        visible_error = torch.log1p(power(visible_update - visible_target) / power(visible_target).clamp_min(1e-4))
        combined = visible_error + combined
        if structure:
            parent = aperture.aperture(base)
            feasible = parent + aperture.aperture(teacher)
            combined = combined + .35 * relative_structure_loss(parent + visible_update, parent, feasible, structure)
    return (combined * active).sum() / active.sum().clamp_min(1)


@torch.no_grad()
def diagnostic(aperture, head, columns, *, structure=False):
    inputs, target, teacher = on_device(tuple(column[:, :1] for column in columns))
    actual = head(*inputs)
    start, update, ideal = (aperture.aperture(wave) for wave in (target, actual, teacher))
    alignment = (actual.conj() * teacher).real.sum(-1) / (actual.norm(dim=-1) * teacher.norm(dim=-1)).clamp_min(1e-10)
    center, edges = update[..., :CENTER], update[..., CENTER:]
    result = (power(start), power(start - update), power(start - ideal), alignment,
              power(actual).sqrt(), power(teacher).sqrt(), power(center).sqrt(), power(edges).sqrt())
    if structure:
        parent = aperture.aperture(inputs[2])
        feasible = parent + ideal
        result += tuple(structure_error(output, feasible, kind)
                        for kind in ('phase', 'envelope') for output in (parent, parent + update))
    return torch.stack(result, dim=-1).cpu()


def smoke(rt, parent, head, inputs, target, teacher, removed):
    aperture = parent.aperture
    observed, anchor, base, old, radius, active = inputs
    update = head(*inputs)
    arm = rt['r31_native_transfer']
    structure = STRUCTURE_ARMS.get(arm)
    criterion = loss(aperture, update, target, teacher, active, base=base, structure=structure, endpoint=arm == ENDPOINT_ARM)
    grad, = torch.autograd.grad(criterion, head.gain.output.weight, retain_graph=bool(structure))
    if structure:
        parent_readout = aperture.aperture(base)
        structure_component = relative_structure_loss(parent_readout + aperture.aperture(update), parent_readout,
                                                       parent_readout + aperture.aperture(teacher), structure)
        structure_grad, = torch.autograd.grad((structure_component * active).sum(), head.gain.output.weight)
        if not structure_grad.isfinite().all() or not structure_grad.abs().any():
            raise ValueError('Native structural objective has no finite nonzero source gradient')
    direct_grad = grad[2 * PROPOSALS:] if head.free_residual else grad
    probe = realize_edit(target, base, old, radius, active)
    bypass = head(*inputs[:-1], torch.zeros_like(active))
    budget_excess = (packet_norm(base + probe - anchor) - .5 * packet_norm(removed)).max()
    if (bypass.any() or not probe.abs().any() or not grad.isfinite().all() or not direct_grad.abs().any()
            or not budget_excess.isfinite() or budget_excess > 2e-5):
        raise ValueError('Native transfer failed feasible teacher, real gradient, budget, or bypass')
    write(Path(rt['run_root']) / 'smoke.json', dict(status='PASS', source_role='U_s',
          transfer_arm=rt['r31_native_transfer'], native_budget=True, bypass=True, gradient=True,
          fixed_noise_redraw=True, budget_excess=float(budget_excess), target_reads=0, F_reads=0,
          structural_gradient=bool(structure)))
    print('R31_NATIVE_TRANSFER_SMOKE PASS', rt['r31_native_transfer'], flush=True)


def fit(rt):
    root, source = (Path(rt[key]) for key in ('run_root', 'source_root'))
    arm = rt['r31_native_transfer']
    structure = STRUCTURE_ARMS.get(arm)
    contract = source_contract(source)
    data, receivers, ids, _ = source_role(source, contract, 'U_s')
    observer, threshold = exact_shape_parent(rt, contract)
    observer.requires_grad_(False)
    dura = dura_model(Path(rt['dura_parent']), contract, DEVICE).eval().requires_grad_(False)
    parent = load_parent(rt, contract)
    panels, heldout, _ = exact_panels(receivers, private=True)
    index = panels[-1, 0]
    item = (ids[index], receivers[index], data[index])
    primary, reference = components(NAMESPACE, VIEWS[-1], item)
    bind_redraw_simulator(rt['release_root'])
    raw, exact, redraw = draw_pair(VIEWS[-1], item)
    if not np.array_equal(primary, raw) or not np.array_equal(reference, exact) or np.array_equal(raw, redraw):
        raise ValueError('The fixed-action redraw must preserve the primary observation and reference')
    torch.manual_seed(SEED)
    head = transfer_head(arm)
    with ThreadPoolExecutor(max_workers=6) as pool:
        smoke_rows = ((ids[i], receivers[i], data[i]) for i in panels[-1, :BATCH])
        probes = list(pool.map(partial(draw_pair, VIEWS[-1]), smoke_rows))
        primary_probe, reference_probe, _ = (as_iq(np.stack(column)) for column in zip(*probes, strict=True))
        smoke(rt, parent, head, *example(observer, dura, threshold, parent, primary_probe, reference_probe))
        build = partial(examples, observer, dura, threshold, parent)
        batches = partial(pair_batches, build, data, ids, receivers)
        cache = []
        for scene, rows in zip(VIEWS, panels, strict=True):
            cache.append(tuple(torch.cat(column) for column in zip(*batches(scene, rows, pool), strict=True)))
            print('R31_NATIVE_TRANSFER_CACHE', scene, len(rows), flush=True)

    rng = np.random.default_rng(PRIVATE_PANEL_SEED + 94)
    optimizer = torch.optim.AdamW(head.parameters(), lr=2e-4, weight_decay=1e-4)
    for step in range(1, STEPS + 1):
        columns = cache[(step - 1) % len(VIEWS)]
        index = torch.tensor(rng.choice(len(columns[0]), BATCH, replace=False).tolist(), dtype=torch.long)
        inputs, target, teacher = on_device(tuple(column[index] for column in columns))
        optimizer.zero_grad(set_to_none=True)
        update = head(*inputs)
        risk = loss(parent.aperture, update, target, teacher, inputs[-1], base=inputs[2],
                    structure=structure, endpoint=arm == ENDPOINT_ARM)
        risk.backward()
        nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step <= 2 or step % 512 == 0:
            print('R31_NATIVE_TRANSFER_UPDATE', step, float(risk.detach()), flush=True)
    del cache
    with (root / FIT_FILE).open('xb') as stream:
        torch.save(head.state_dict(), stream)
    head.eval().requires_grad_(False)
    evidence = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for scene in (VIEWS[0], VIEWS[1], VIEWS[-1]):
            rows = torch.cat([diagnostic(parent.aperture, head, column, structure=bool(structure))
                              for column in batches(scene, heldout, pool)])
            if not rows.isfinite().all():
                raise ValueError('Nonfinite source-U native transfer diagnostics')
            evidence[scene] = dict(n=len(rows), mean=rows.mean(0).tolist())
    metrics = (*METRICS, *STRUCTURE_METRICS) if structure else METRICS
    write(root / 'source-u-holdout.json', dict(metrics=list(metrics), arm=arm, by_scene=evidence, target_reads=0))
    write(root / 'fit.json', dict(status='SOURCE_FROZEN', objective=fit_objective(arm), transfer_arm=arm,
          source_role='U_s', source_contract=contract['protocol'], parent=R31_PAIRED_PRIVATE_RUN,
          seed=SEED, steps=STEPS, physical_packets=panels.size, heldout_packets=len(heldout), views_per_packet=2,
          parameters=sum(p.numel() for p in head.parameters()), F_reads=0, TX_reads=0, V_reads=0, target_reads=0))


def frozen_transfer(rt, contract):
    root = Path(rt['run_root'])
    arm = rt['r31_native_transfer']
    stamp, smoke = (read(root / name) for name in ('fit.json', 'smoke.json'))
    structure = arm in STRUCTURE_ARMS
    expected = dict(status='SOURCE_FROZEN', objective=fit_objective(arm),
                    transfer_arm=arm, source_role='U_s',
                    source_contract=contract['protocol'], parent=R31_PAIRED_PRIVATE_RUN, views_per_packet=2,
                    steps=STEPS, seed=SEED, F_reads=0, TX_reads=0, V_reads=0, target_reads=0)
    if (any(stamp[key] != value for key, value in expected.items()) or (smoke['status'], smoke['transfer_arm']) != ('PASS', arm)
            or smoke.get('structural_gradient', False) != structure):
        raise ValueError('Incomplete or incompatible native transfer fit')
    parent = load_parent(rt, contract)
    head = transfer_head(arm)
    head.load_state_dict(torch.load(root / FIT_FILE, map_location=DEVICE, weights_only=True))
    return FrozenNativeTransfer(parent, head).eval().requires_grad_(False)
