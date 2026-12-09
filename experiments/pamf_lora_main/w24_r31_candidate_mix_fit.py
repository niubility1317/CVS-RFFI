"""Fit LoRa correction weights without classifier access or target observations."""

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
from .w24_r31_candidate_mix import CandidateMixer, MIX_MODES, MIX_OBJECTIVE, mixing_inputs
from .w24_r31_candidate_span_oracle import build_span, fit_span, frozen_heads
from .w24_r31_consensus import packet_mse
from .w24_r31_consensus_fit import nominal_parent
from .w24_r31_native_transfer import native_budget
from .w24_r31_native_transfer_fit import example
from .w24_r31_paired_private_fit import pair_batches


FIT_FILE = 'r31-candidate-mixer.pt'
STEPS = 2048
FIT_BATCH = 8


def prepare(inputs, nominal, origin, experts):
    observed, _, base, old, radius, active = inputs
    root, directions, features = mixing_inputs(observed, base, nominal, origin, experts)
    candidates = tuple(edit - origin for edit in experts)
    return root, candidates, directions, features, old + origin, radius, active


def readout(model, prepared, *, controls):
    root, candidates, directions, features, center, radius, active = prepared
    space = build_span(root, candidates, by_chirp=True)
    learned = model(features, directions, root, space, center, radius)
    learned = torch.where(active[:, None], learned, root)
    if controls:
        wanted = torch.stack((root, *candidates)).mean(0)
        equal = fit_span(space, wanted, root, center, radius)
        return root, torch.where(active[:, None], equal, root), learned
    return learned


def expert_edits(alternatives, inputs, nominal, origin):
    return tuple(model(inputs, nominal, origin)[0][mode] for model, mode in alternatives)


class FrozenCandidateMix(nn.Module):
    def __init__(self, parent, alternatives, model):
        super().__init__()
        self.parent = parent
        self.experts = nn.ModuleList(expert for expert, _ in alternatives)
        self.indices = tuple(index for _, index in alternatives)
        self.model = model

    def forward(self, *terms):
        observed, _, anchor, removed, active = terms
        controls = self.parent.parent(*terms)
        base = controls[-2]
        old, radius = native_budget(base, anchor, removed)
        inputs = (observed, anchor, base, old, radius, active)
        nominal = self.parent.head.details(*inputs)
        experts = expert_edits(zip(self.experts, self.indices, strict=True), inputs, nominal.edit, nominal.origin)
        data = prepare(inputs, nominal.edit, nominal.origin, experts)
        origin = base + nominal.origin
        _, equal, learned = readout(self.model, data, controls=True)
        return (*controls, base + nominal.edit, origin + equal, origin + learned)


def source_identity(rt, contract):
    return dict(objective=MIX_OBJECTIVE, transfer_arm=rt['r31_native_transfer'],
                source_role='U_s', source_contract=contract['protocol'],
                nominal_parent=Path(rt['learned_checkpoint']).name,
                siblings=[Path(path).name for path in rt['candidate_roots']],
                seed=SEED, views_per_packet=2, F_reads=0, TX_reads=0, V_reads=0, target_reads=0)


@torch.no_grad()
def pack(example_fn, baseline, alternatives, primary, reference, redraw):
    data = []
    for raw in (primary, redraw):
        inputs, exact, *_ = example_fn(raw, reference)
        result = baseline.details(*inputs)
        experts = expert_edits(alternatives, inputs, result.edit, result.origin)
        data.append((*inputs, result.edit, result.origin, *experts, exact - result.origin))
    return tuple(torch.stack(values, dim=1).cpu() for values in zip(*data, strict=True))


def unpack(columns):
    *inputs, nominal, origin, first, second, third, fourth, exact = (
        column.flatten(0, 1).to(DEVICE) for column in columns)
    return prepare(inputs, nominal, origin, (first, second, third, fourth)), exact


def verify_geometry(prepared, results):
    root, candidates, _, _, center, radius, active = prepared
    torch.testing.assert_close(results[0], root, atol=0., rtol=0.)
    space = build_span(root, candidates, by_chirp=True)
    for edit in results:
        capped = ((center + edit).norm(dim=-1) > radius + 3e-5) & active
        if not edit.isfinite().all() or capped.any() or torch.count_nonzero(edit[~active]):
            raise ValueError('Learned combination breaks the native budget or clean bypass')
        torch.testing.assert_close(edit.norm(dim=-1), root.norm(dim=-1), atol=3e-5, rtol=5e-4)
        if (space.project(edit) - edit).norm(dim=-1).max() > 5e-5:
            raise ValueError('Learned combination left the native candidate direction space')


def loss(aperture, estimate, exact, nominal, active):
    baseline = packet_mse(aperture(exact - nominal)).clamp_min(1e-5)
    error = packet_mse(aperture(exact - estimate))
    return ((error / baseline) * active).sum() / active.sum().clamp_min(1)


def fit(rt):
    root, source = (Path(rt[key]) for key in ('run_root', 'source_root'))
    contract = source_contract(source)
    data, receivers, ids, _ = source_role(source, contract, 'U_s')
    parent = nominal_parent(rt, contract)
    _, alternatives = frozen_heads(rt, contract)
    observer, threshold = exact_shape_parent(rt, contract)
    observer.eval().requires_grad_(False)
    dura = dura_model(Path(rt['dura_parent']), contract, DEVICE).eval().requires_grad_(False)
    aperture = parent.parent.aperture.aperture
    example_fn = partial(example, observer, dura, threshold, parent.parent)
    batch = partial(pair_batches, partial(pack, example_fn, parent.head, alternatives), data, ids, receivers)
    panels, held, _ = exact_panels(receivers, private=True)
    panels = panels[:, ::2]
    bind_redraw_simulator(rt['release_root'])
    stamp = source_identity(rt, contract)
    torch.manual_seed(SEED)
    model = CandidateMixer().to(DEVICE)

    with ThreadPoolExecutor(max_workers=6) as pool:
        samples = next(batch(VIEWS[-1], panels[-1, :2], pool))
        prepared, exact = unpack(samples)
        with torch.no_grad():
            origin, equal, learned = readout(model, prepared, controls=True)
            verify_geometry(prepared, (origin, equal, learned))
            torch.testing.assert_close(origin, learned, atol=2e-5, rtol=2e-5)
        if not prepared[-1].any():
            raise ValueError('Real source-U smoke needs at least one active correction')
        estimate = readout(model, prepared, controls=False)
        objective = loss(aperture, estimate, exact, prepared[0], prepared[-1])
        gradient, = torch.autograd.grad(objective, model.weights.weight)
        if not torch.isfinite(gradient).all() or not torch.count_nonzero(gradient):
            raise ValueError('Source-U W24 supervision did not reach the mixing coefficients')
        write(root / 'smoke.json', dict(stamp, status='PASS', observations=len(exact)))
        print('R31_CANDIDATE_MIX_REAL_SOURCE_SMOKE PASS', flush=True)
        cache = []
        for scene, rows in zip(VIEWS, panels, strict=True):
            cache.append(tuple(torch.cat(series) for series in zip(*batch(scene, rows, pool), strict=True)))
            print('R31_CANDIDATE_MIX_CACHE', scene, len(rows), flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    rng = np.random.default_rng(SEED + 186)
    for step in range(1, STEPS + 1):
        scene = cache[(step - 1) % len(cache)]
        indices = torch.tensor(rng.choice(len(scene[0]), FIT_BATCH, replace=False).tolist(), dtype=torch.long)
        prepared, exact = unpack(tuple(column[indices] for column in scene))
        optimizer.zero_grad(set_to_none=True)
        estimate = readout(model, prepared, controls=False)
        objective = loss(aperture, estimate, exact, prepared[0], prepared[-1])
        objective.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step <= 2 or step % 128 == 0:
            print('R31_CANDIDATE_MIX_UPDATE', step, float(objective.detach()), flush=True)
    del cache
    with (root / FIT_FILE).open('xb') as stream:
        torch.save(model.state_dict(), stream)
    model.eval().requires_grad_(False)
    evidence = {}
    with torch.no_grad(), ThreadPoolExecutor(max_workers=6) as pool:
        for scene in VIEWS:
            sampled = []
            for columns in batch(scene, held, pool):
                prepared, exact = unpack(tuple(column[:, :1] for column in columns))
                estimates = readout(model, prepared, controls=True)
                sampled.append(torch.stack(tuple(packet_mse(aperture(value - exact)) for value in estimates), dim=-1))
            values = torch.cat(sampled)
            if not values.isfinite().all():
                raise ValueError('Nonfinite held-out mixer W24 errors')
            evidence[scene] = dict(n=len(values), mean=values.mean(dim=0).tolist())
    write(root / 'source-u-holdout.json', dict(metrics=MIX_MODES, by_scene=evidence, target_reads=0))
    write(root / 'fit.json', dict(stamp, status='SOURCE_FROZEN', physical_packets=panels.size,
                                heldout_packets=len(held), steps=STEPS,
                                parameters=sum(weight.numel() for weight in model.parameters())))


def frozen_mix(rt, contract):
    root = Path(rt['run_root'])
    stamp = source_identity(rt, contract)
    for filename, expected in (('smoke.json', dict(stamp, status='PASS')),
                               ('fit.json', dict(stamp, status='SOURCE_FROZEN', steps=STEPS))):
        values = read(root / filename)
        if any(values.get(key) != value for key, value in expected.items()):
            raise ValueError('Incompatible source-only candidate mixer')
    parent = nominal_parent(rt, contract)
    _, experts = frozen_heads(rt, contract)
    model = CandidateMixer().to(DEVICE)
    model.load_state_dict(torch.load(root / FIT_FILE, map_location=DEVICE, weights_only=True))
    return FrozenCandidateMix(parent, experts, model).eval().requires_grad_(False)
