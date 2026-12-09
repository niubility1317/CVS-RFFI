"""Supervise how the realizable private repair changes with a fixed-action noise draw."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments.cric_dura_comparison.io import write
from .full_packet_views import source_role
from .w24_factor_audit import trace_components
from .w24_observation_anchor_run import (
    BATCH, DEVICE, R31_RISK_MIX_RUN, SEED, VIEWS, as_iq, bind_redraw_simulator, components,
    dura_model, exact_shape_parent, source_contract, source_tools,
)
from .w24_observation_exact_fit import PRIVATE_PANEL_SEED, exact_panels
from .w24_r31_aperture_complement import ApertureLift
from .w24_r31_direction_dose_fit import (
    FIT_FILE, METRICS, NAMESPACE, STEPS, Heads, component_alignment, diagnostic, example, objective, parent_model,
)
from .w24_r31_private_direction import PAIR_ARMS, PAIR_OBJECTIVE
from .w24_r31_residual_split_fit import r31_terms


PAIR_WEIGHT = .35


def draw_pair(scene, packet, *, redraw_count=1):
    physical, receiver, wave = packet
    if scene == 'clean':
        return (wave,) * (2 + redraw_count)
    primary, exact, _, *draws = trace_components(wave, scene, receiver, physical, NAMESPACE, redraw=redraw_count)
    return primary, exact.astype(np.complex64), *draws


@torch.no_grad()
def examples(dura, observer, threshold, aperture, parent, primary, exact, paired):
    terms_a, scale_a = r31_terms(dura, observer, threshold, primary)
    terms_b, scale_b = r31_terms(dura, observer, threshold, paired)
    results = []
    for terms, scale in ((terms_a, scale_a), (terms_b, scale_b)):
        inputs, base, removed, target, teacher = example(aperture, parent, terms, exact / scale,
                                                         start_at_r31=True, pooled=True)
        results.append((*inputs, base, removed, target, teacher))
    grouped = tuple(torch.stack((one, two), dim=1) for one, two in zip(*results, strict=True))
    return *grouped, (scale_b / scale_a)[..., None]


def pair_batches(build, data, ids, receivers, scene, rows, workers, *, view_builder=draw_pair):
    stream = workers.map(partial(view_builder, scene), ((ids[i], receivers[i], data[i]) for i in rows))
    for start in range(0, len(rows), BATCH):
        raw = [next(stream) for _ in range(min(BATCH, len(rows) - start))]
        yield build(*(as_iq(np.stack(column)) for column in zip(*raw, strict=True)))


def paired_delta(wave, ratio):
    primary, paired = wave.unflatten(0, (-1, 2)).unbind(1)
    return primary - paired * ratio


def pair_alignment(actual, expected, axis, ratio):
    return component_alignment(paired_delta(actual, ratio), paired_delta(expected, ratio), axis[::2])[1]


def unpack(grouped):
    *samples, ratio = grouped
    *inputs, base, removed, target, teacher = (value.flatten(0, 1) for value in samples)
    return inputs, base, removed, target, teacher, ratio


def loss(aperture, base, target, teacher, estimate, maximum, dose, inputs, ratio, arm):
    shared = objective(aperture, base, target, teacher, estimate, maximum, dose, inputs, 'feasible')
    actual, wanted = (aperture.aperture(wave) for wave in (estimate, teacher))
    axis, active = inputs[1], inputs[4]
    if arm == 'redraw_pair':
        alignment = pair_alignment(actual, wanted, axis, ratio)
        active = active.unflatten(0, (-1, 2)).all(1)
    else:
        alignment = component_alignment(actual, wanted, axis)[1]
    return shared + PAIR_WEIGHT * ((1. - alignment) * active).sum() / active.sum().clamp_min(1.)


@torch.no_grad()
def measurements(aperture, heads, grouped):
    inputs, base, removed, target, teacher, ratio = unpack(grouped)
    singles = diagnostic(aperture, heads, [value[::2] for value in inputs], base[::2], removed[::2],
                         target[::2], teacher[::2], split=True)
    wanted = aperture.aperture(teacher)
    paired = [torch.zeros(len(ratio), device=ratio.device)]
    for model in heads.values():
        actual = aperture.aperture(model(aperture, inputs, removed)[0])
        paired.append(pair_alignment(actual, wanted, inputs[1], ratio))
    return torch.cat((singles, torch.stack(paired, dim=1)[..., None]), dim=-1)


def fit(rt):
    root, source = (Path(rt[key]) for key in ('run_root', 'source_root'))
    contract = source_contract(source)
    data, receivers, ids, _ = source_role(source, contract, 'U_s')
    observer, threshold = exact_shape_parent(rt, contract)
    observer.requires_grad_(False)
    dura = dura_model(Path(rt['dura_parent']), contract, DEVICE).eval().requires_grad_(False)
    frontend, _ = source_tools(rt, DEVICE)
    aperture = ApertureLift(frontend).to(DEVICE)
    parent = parent_model(rt, contract)
    panels, heldout, _ = exact_panels(receivers, private=True)
    smoke_packet = (ids[panels[-1, 0]], receivers[panels[-1, 0]], data[panels[-1, 0]])
    legacy = components(NAMESPACE, VIEWS[-1], smoke_packet)
    bind_redraw_simulator(rt['release_root'])
    raw_a, exact, raw_b = draw_pair(VIEWS[-1], smoke_packet)
    if not np.array_equal(legacy[0], raw_a) or not np.array_equal(legacy[1], exact) or np.array_equal(raw_a, raw_b):
        raise ValueError('Same-action source redraw did not preserve primary and exact observations')
    build = partial(examples, dura, observer, threshold, aperture, parent)
    batches = partial(pair_batches, build, data, ids, receivers)
    torch.manual_seed(SEED)
    heads = Heads(packet=True, pooled=True, split=True, paired=True).to(DEVICE)
    cache = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        grouped = next(batches(VIEWS[-1], panels[-1, :BATCH], pool))
        inputs, base, removed, target, teacher, ratio = unpack(grouped)
        wanted = aperture.aperture(teacher)
        if not inputs[4].unflatten(0, (-1, 2)).all(1).any() or not paired_delta(wanted, ratio).abs().any():
            raise ValueError('Expected active same-action teacher differences')
        off = (*inputs[:4], torch.zeros_like(inputs[4]), *inputs[5:])
        for arm, network in heads.items():
            edit, maximum, dose = network(aperture, inputs, removed)
            value = loss(aperture, base, target, teacher, edit, maximum, dose, inputs, ratio, arm)
            parameters = (network.field.output.weight, network.dose[-1].weight, network.context.attention.in_proj_weight)
            gradients = torch.autograd.grad(value, parameters)
            if (network(aperture, off, removed)[0].any()
                    or any(not grad.isfinite().all() or not grad.abs().any() for grad in gradients)):
                raise ValueError(f'Missing true-source gradient or bypass for {arm}')
        write(root / 'smoke.json', dict(status='PASS', source_role='U_s', R89_bypass=True,
              native_teacher=True, two_gradients=True, packet_direction=True, native_budget=True,
              split_direction=True, paired_private=True, fixed_noise_redraw=True, F_reads=0, target_reads=0))
        print('R31_PAIRED_PRIVATE_SMOKE PASS', flush=True)
        for scene, rows in zip(VIEWS, panels, strict=True):
            blocks = [tuple(value.cpu() for value in data) for data in batches(scene, rows, pool)]
            cache.append(tuple(torch.cat(column) for column in zip(*blocks, strict=True)))
            print('R31_PAIRED_PRIVATE_CACHE', scene, len(rows), flush=True)

    rng = np.random.default_rng(PRIVATE_PANEL_SEED + 94)
    optimizers = {name: torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
                  for name, model in heads.items()}
    for step in range(1, STEPS + 1):
        columns = cache[(step - 1) % len(VIEWS)]
        index = torch.tensor(rng.choice(len(columns[0]), BATCH, replace=False).tolist(), dtype=torch.long)
        inputs, base, removed, target, teacher, ratio = unpack(tuple(column[index].to(DEVICE) for column in columns))
        updates = {}
        for arm, optimizer in optimizers.items():
            optimizer.zero_grad(set_to_none=True)
            edit, maximum, dose = heads[arm](aperture, inputs, removed)
            value = loss(aperture, base, target, teacher, edit, maximum, dose, inputs, ratio, arm)
            value.backward()
            nn.utils.clip_grad_norm_(heads[arm].parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            updates[arm] = float(value.detach())
        if step <= 2 or step % 512 == 0:
            print('R31_PAIRED_PRIVATE_UPDATE', step, updates, flush=True)
    del cache
    with (root / FIT_FILE).open('xb') as stream:
        torch.save(heads.state_dict(), stream)
    heads.eval().requires_grad_(False)
    evidence = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for scene in (VIEWS[0], VIEWS[1], VIEWS[-1]):
            rows = torch.cat([measurements(aperture, heads, group).cpu() for group in batches(scene, heldout, pool)])
            if not rows.isfinite().all():
                raise ValueError('Nonfinite held-out paired private direction measurements')
            evidence[scene] = dict(n=len(rows), mean=rows.mean(0).tolist())
    names = (*METRICS, 'common_alignment', 'private_alignment', 'paired_private_alignment')
    write(root / 'source-u-holdout.json', dict(metrics=list(names), modes=['r31', *heads], by_scene=evidence, target_reads=0))
    write(root / 'fit.json', dict(status='SOURCE_FROZEN', objective=PAIR_OBJECTIVE, source_role='U_s',
          source_contract=contract['protocol'], parent=R31_RISK_MIX_RUN, seed=SEED, steps=STEPS,
          physical_packets=panels.size, heldout_packets=len(heldout), views_per_packet=2, arms=list(PAIR_ARMS),
          parameters_per_arm=sum(p.numel() for p in next(iter(heads.values())).parameters()),
          F_reads=0, TX_reads=0, V_reads=0, target_reads=0))
