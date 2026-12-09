"""Continue the measured-space DURA inverse on generic source perturbations."""

from copy import deepcopy
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read, tensor, write
from .data import SOURCE
from .full_packet_views import source_role
from .w24_factor_audit import load_classifier
from .w24_joint_pamf import training_labels
from .w24_observation_anchor_run import DEVICE, SEED, dura_model, exact_shape_parent, source_contract
from .w24_packet_reconstruction import source_tools
from .w24_r31_aperture_complement import CENTER
from .w24_r31_consensus import packet_mse
from .w24_r31_consensus_fit import FrozenConsensus
from .w24_r31_delta_phase_fit import verify_geometry
from .w24_r31_direction_metric_fit import active_mean
from .w24_r31_native_transfer_fit import example
from .w24_r31_visible_residual import CALIBRATION_ARMS, COORDINATE_ARM, GUARD_ARM, VISIBLE_NOISE_ARM, visible_readouts
from .w24_r31_visible_residual_fit import frozen_visible_residual, prepare_views, train_loss, unpack
from .w24_r31_visible_supervision import coordinate_loss, feasible_coordinates
from .w24_strong_source import StrongSourceMix


WEIGHTS = 'r31-task-visible.pt'
STEPS, FIT_BATCH, CACHE_BATCH = 2048, 4, 8
MARGIN_SLACK = .15


def stamp(rt, contract):
    arm = rt['r31_native_transfer']
    guarded = arm in (GUARD_ARM, *CALIBRATION_ARMS)
    identity = dict(objective='r188_w24_generic_margin_guard_v1', transfer_arm=arm,
                    source_contract=contract['protocol'], source_role='L_s_and_U_s', views_per_packet=2,
                    visible_parent=Path(rt['visible_task_parent']).name, seed=SEED,
                    frozen_E104_in_fit=guarded, L_TX_used=guarded, U_TX_reads=0, V_reads=0, target_reads=0,
                    practical_reads=0, simulator_component_reads=0)
    if arm in CALIBRATION_ARMS:
        identity.update(calibration_parent=Path(rt['margin_task_parent']).name,
                        supervised_coordinates=arm == COORDINATE_ARM, generic_seed_offset=16)
    return identity


def reader_input(metric, wave):
    frame = metric(wave)
    rms = frame[..., :CENTER].abs().square().mean(dim=(-2, -1), keepdim=True).clamp_min(1e-24).sqrt()
    frame = frame / rms
    return torch.stack((frame.real, frame.imag), dim=-2)


def true_margin(logits, labels):
    chosen = logits.gather(1, labels[:, None]).squeeze(1)
    rival = logits.scatter(1, labels[:, None], -torch.inf).amax(1)
    return chosen - rival


def margin_objective(logits, baseline, labels, active):
    """Learn true TX margins while limiting damage to the R188 correct decisions."""
    ce = active_mean(F.cross_entropy(logits, labels, reduction='none'), active)
    previous = true_margin(baseline.detach(), labels)
    current = true_margin(logits, labels)
    protected = active & (previous > 0.)
    harm = active_mean(F.relu(previous - current - MARGIN_SLACK), protected)
    return ce, harm


def reader_objective(reader, metric, base, exact, legacy, output, active, labels):
    labeled = len(labels)
    logits, features = reader(reader_input(metric, base + output))
    with torch.no_grad():
        baseline = reader(reader_input(metric, base[:labeled] + legacy[:labeled]))[0]
        clean_features = reader(reader_input(metric, base[labeled:] + exact[labeled:]))[1]
    ce, harm = margin_objective(logits[:labeled], baseline, labels, active[:labeled])
    feature_error = 1. - F.cosine_similarity(features[labeled:], clean_features, dim=1, eps=1e-6)
    feature = active_mean(feature_error, active[labeled:])
    return ce, harm, feature


def partition(receivers, per_rx, rng):
    picks = [rng.choice(np.flatnonzero(receivers == rx), per_rx + 20, replace=False) for rx in SOURCE]
    return np.concatenate([rows[:per_rx] for rows in picks]), np.concatenate([rows[per_rx:] for rows in picks])


@torch.no_grad()
def generic_batch(source, rows, generic, rng, example_fn, previous, metric):
    clean = tensor(source[rows].view(np.float32), DEVICE).view(torch.complex64)
    clean = clean / clean.abs().square().mean(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
    shaped = clean.unflatten(-1, (8, 1024))
    primary, peer = (generic(shaped, rng).flatten(-2) for _ in range(2))
    return prepare_views(example_fn, previous, metric, primary, clean, peer)


def previous_visible(rt, contract):
    frozen = dict(rt, run_root=rt['visible_task_parent'], r31_native_transfer=VISIBLE_NOISE_ARM)
    return frozen_visible_residual(frozen, contract)


def fit(rt):
    source, root = (Path(rt[key]) for key in ('source_root', 'run_root'))
    contract = source_contract(source)
    identity = stamp(rt, contract)
    if 'calibration_parent' in identity:
        parent = dict(rt, run_root=rt['margin_task_parent'], r31_native_transfer=GUARD_ARM)
        visible = frozen_task_visible(parent, contract)
    else:
        visible = previous_visible(rt, contract)
    network, metric = visible.head.network, visible.head.metric
    previous = FrozenConsensus(visible.parent, visible.head.prior)
    teacher_net = deepcopy(network) if identity.get('supervised_coordinates') else None
    network.train().requires_grad_(True)
    observer, threshold = exact_shape_parent(rt, contract)
    observer.eval().requires_grad_(False)
    dura = dura_model(Path(rt['dura_parent']), contract, DEVICE).eval().requires_grad_(False)
    example_fn = partial(example, observer, dura, threshold, previous.parent.parent)
    records = tuple(source_role(source, contract, arm) for arm in ('L_s', 'U_s'))
    reader = load_classifier(rt, contract, DEVICE) if identity['frozen_E104_in_fit'] else None
    labels = training_labels(source, contract) if reader is not None else None
    rng = torch.Generator(device=DEVICE).manual_seed(SEED + 210)
    strong_rng = torch.Generator(device=DEVICE).manual_seed(SEED + 211)
    _, augment = source_tools(rt, DEVICE)
    generic = StrongSourceMix(augment, strong_rng, DEVICE, enabled=True)
    order = np.random.default_rng(SEED + 212)
    panels = [partition(receivers, count, order) for (_, receivers, _, _), count in zip(records, (160, 320), strict=True)]

    def pack(data, rows):
        return generic_batch(data, rows, generic, rng, example_fn, previous, metric)

    def labeled_rows(rows):
        return torch.tensor(labels[rows].tolist(), dtype=torch.long, device=DEVICE).repeat_interleave(2)

    def targets(group, l_rows):
        rows, target, power, fraction = feasible_coordinates(metric, previous.parent.parent.aperture, reader,
                                                              teacher_net, unpack(group), labeled_rows(l_rows))
        return tuple(value.unflatten(0, (-1, 2)).cpu() for value in (rows, target, power, fraction))

    def evaluate(packed, all_outputs=False):
        inputs, nominal, origin, _, _, start, *_ = packed
        return visible_readouts(network, metric, inputs, nominal, origin, start, all_outputs=all_outputs)

    def unpack_groups(*groups):
        return unpack(tuple(torch.cat(views, dim=0) for views in zip(*groups, strict=True)))

    def criterion(packed, end, proposal, l_rows, target=None):
        component = train_loss(metric, packed, end, proposal, exact_noise_proposal=False)
        if reader is None:
            return component, ()
        inputs, _, _, exact, _, start, *_ = packed
        y = labeled_rows(l_rows)
        parts = reader_objective(reader, metric, inputs[2], exact, start.legacy, end, inputs[-1], y)
        ce, harm, features = parts
        value = component + .30 * ce + .40 * harm + .50 * features
        if target is not None:
            basis, wanted, power, _ = (part.flatten(0, 1).to(DEVICE) for part in target)
            projected = coordinate_loss(basis, wanted, power, proposal[:len(y)], inputs[-1][:len(y)])
            value = value + .50 * projected
            parts = (*parts, projected)
        return value, parts

    first_rows = panels[0][0][:FIT_BATCH]
    smoke_parts = [pack(data, rows[:FIT_BATCH]) for (data, *_), (rows, _) in zip(records, panels, strict=True)]
    packed = unpack_groups(*smoke_parts)
    inputs, _, _, exact, scale, start, *_ = packed
    if not inputs[-1][:2 * FIT_BATCH].any() or not inputs[-1][2 * FIT_BATCH:].any():
        raise ValueError('Generic source smoke requires active examples from both permitted source roles')
    clean = ((inputs[2] + exact) * scale).unflatten(0, (-1, 2))
    torch.testing.assert_close(clean[:, 0], clean[:, 1], rtol=3e-5, atol=3e-6)
    pair = (inputs[0] * scale).unflatten(0, (-1, 2))
    if torch.equal(pair[:, 0], pair[:, 1]):
        raise ValueError('Generic source perturbations are not independent')
    values, request = evaluate(packed, all_outputs=True)
    verify_geometry(packed, values[2:])
    smoke_target = targets(smoke_parts[0], first_rows) if teacher_net is not None else None
    if smoke_target is not None and (not smoke_target[0].count_nonzero() or not smoke_target[1].isfinite().all()):
        raise ValueError('Source coordinate teacher has no finite decision-sensitive direction')
    loss, terms = criterion(packed, values[2], request, first_rows, smoke_target)
    if terms:
        task_gradient, = torch.autograd.grad(terms[0] + terms[2], network.field.direct.weight, retain_graph=True)
        if not task_gradient.isfinite().all() or not task_gradient.count_nonzero():
            raise ValueError('Frozen E104 objective has no gradient to the visible residual estimator')
    gradient, = torch.autograd.grad(loss, network.field.direct.weight)
    if not gradient.isfinite().all() or not gradient.count_nonzero():
        raise ValueError('Generic source objective has no valid recovery gradient')
    write(root / 'smoke.json', dict(identity, status='PASS'))
    print('R31_TASK_VISIBLE_REAL_CHECKPOINT_SMOKE PASS', flush=True)
    del packed, values, request, terms, loss, gradient, smoke_parts, smoke_target

    if 'generic_seed_offset' in identity:
        rng.manual_seed(SEED + 210 + identity['generic_seed_offset'])
        strong_rng.manual_seed(SEED + 211 + identity['generic_seed_offset'])

    caches = []
    coordinate_cache = None
    for role, (data, *_), (rows, _) in zip(('L_s', 'U_s'), records, panels, strict=True):
        batches = [rows[i:i+CACHE_BATCH] for i in range(0, len(rows), CACHE_BATCH)]
        groups = [pack(data, batch) for batch in batches]
        if teacher_net is not None and role == 'L_s':
            columns = zip(*(targets(group, batch) for group, batch in zip(groups, batches, strict=True)), strict=True)
            coordinate_cache = tuple(torch.cat(column) for column in columns)
            accepted = int(coordinate_cache[-1].count_nonzero())
            print('R31_TASK_VISIBLE_COORDINATE_TEACHERS', accepted, coordinate_cache[-1].numel(), flush=True)
        caches.append(tuple(torch.cat(fields) for fields in zip(*groups, strict=True)))
        print('R31_TASK_VISIBLE_CACHE', len(rows), flush=True)
        del groups

    optimizer = torch.optim.AdamW(network.parameters(), lr=8e-5, weight_decay=1e-4)
    for step in range(1, STEPS + 1):
        selected = tuple(order.choice(len(rows), FIT_BATCH, replace=False) for rows, _ in panels)
        cache_indices = [torch.tensor(rows.tolist(), dtype=torch.long) for rows in selected]
        packed = unpack_groups(*(tuple(field[indices] for field in cache)
                                 for cache, indices in zip(caches, cache_indices, strict=True)))
        optimizer.zero_grad(set_to_none=True)
        output, proposal = evaluate(packed)
        target = tuple(field[cache_indices[0]] for field in coordinate_cache) if coordinate_cache is not None else None
        value, parts = criterion(packed, output, proposal, panels[0][0][selected[0]], target)
        value.backward()
        nn.utils.clip_grad_norm_(network.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step <= 2 or step % 128 == 0:
            print('R31_TASK_VISIBLE_UPDATE', step, float(value.detach()), *(float(term.detach()) for term in parts), flush=True)

    del caches
    network.eval().requires_grad_(False)
    fit_evidence = {}
    with torch.no_grad():
        for role, (data, *_), (_, rows) in zip(('L_s', 'U_s'), records, panels, strict=True):
            errors, scores = [], []
            for i in range(0, len(rows), CACHE_BATCH):
                group = rows[i:i+CACHE_BATCH]
                packed = unpack(pack(data, group))
                outputs, _ = evaluate(packed, all_outputs=True)
                verify_geometry(packed, outputs[2:])
                inputs, _, _, exact, *_ = packed
                errors.append(torch.stack(tuple(packet_mse(metric(edit - exact)) for edit in outputs), dim=-1))
                if reader is not None and role == 'L_s':
                    y = labeled_rows(group)
                    scores.append(torch.stack(tuple(reader(reader_input(metric, inputs[2] + edit))[0].argmax(1) == y
                                                    for edit in outputs), dim=-1))
            fit_evidence[role] = dict(packets=len(rows), generic_w24_mse=torch.cat(errors).mean(0).tolist())
            if scores:
                fit_evidence[role]['generic_correct'] = torch.cat(scores).sum(0).tolist()
    with (root / WEIGHTS).open('xb') as stream:
        torch.save(network.state_dict(), stream)
    write(root / 'source-generic-holdout.json', dict(fit_evidence, target_reads=0))
    write(root / 'fit.json', dict(identity, status='SOURCE_FROZEN', steps=STEPS,
                                physical_packets=sum(len(rows) for rows, _ in panels),
                                **({'coordinate_teachers': accepted,
                                    'coordinate_training_observations': coordinate_cache[-1].numel()}
                                   if coordinate_cache is not None else {}),
                                parameters=sum(p.numel() for p in network.parameters())))


def frozen_task_visible(rt, contract):
    root = Path(rt['run_root'])
    identity = stamp(rt, contract)
    for filename, expected in (('smoke.json', dict(identity, status='PASS')),
                               ('fit.json', dict(identity, status='SOURCE_FROZEN', steps=STEPS))):
        evidence = read(root / filename)
        if any(evidence.get(key) != value for key, value in expected.items()):
            raise ValueError('Incompatible generic-task recovery checkpoint')
    model = previous_visible(rt, contract)
    model.head.network.load_state_dict(torch.load(root / WEIGHTS, map_location=DEVICE, weights_only=True))
    return model.eval().requires_grad_(False)
