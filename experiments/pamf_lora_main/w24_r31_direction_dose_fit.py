"""Separate a realizable W24 edit direction from its native chirp dose."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read, write

from .full_packet_views import source_role
from .w24_multiscale_phase import PhaseField
from .w24_observation_anchor_run import (
    BATCH, DEVICE, R31_RISK_MIX_RUN, SEED, VIEWS, dura_model, exact_shape_parent,
    source_contract, source_tools,
)
from .w24_observation_exact_fit import PRIVATE_PANEL_SEED, exact_panels
from .w24_observation_residual import CHIRP_POINTS
from .w24_r31_aperture_complement import (
    CENTER, EDGE, ApertureLift, drop_span, native_edit, restrict, shape_inputs, tile_coordinates,
)
from .w24_r31_aperture_complement_fit import parent_model, power, risk
from .w24_r31_context_prior_fit import source_batches


STEPS = 2560
ARMS = ('waveform', 'feasible', 'feasible_outside')
FIT_FILE = 'r31-direction-dose.pt'
NAMESPACE = 'lora-r31-aperture-complement-v1'
OBJECTIVE = 'r31_lifted_direction_and_dose_v1'
METRICS = ('w24_error', 'full_alignment', 'outside_alignment', 'native_to_oracle_dose', 'dose_fraction')


def scale_chirps(wave, dose):
    return (wave.unflatten(-1, (-1, CHIRP_POINTS)) * dose[..., None]).flatten(-2)


class DirectionDose(nn.Module):
    def __init__(self):
        super().__init__()
        self.field = PhaseField(11, 2)
        nn.init.normal_(self.field.output.weight, std=.002)
        self.dose = nn.Sequential(nn.Linear(22, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.dose[-1].weight)
        nn.init.constant_(self.dose[-1].bias, -3.)

    def forward(self, aperture, inputs, removed):
        features, axis, sigma, budget, active, gains, _, _ = inputs
        parts = [self.field(piece.flatten(0, 1)).unflatten(0, axis.shape[:2])
                 for piece in features.split((CENTER, EDGE, EDGE), dim=-1)]
        u, v = torch.cat(parts, dim=-1).tanh().unbind(2)
        requested = torch.complex(u, v) * axis * sigma
        direction = restrict(requested, gains, requested.detach().norm(dim=-1, keepdim=True), active)
        unit = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        maximum = native_edit(aperture, unit * budget, removed)
        detail = torch.cat((features.mean(-1), features.square().mean(-1).sqrt()), dim=-1)
        dose = self.dose(detail).sigmoid().squeeze(-1)
        return scale_chirps(maximum, dose), maximum, dose


class Heads(nn.ModuleDict):
    def __init__(self):
        original = DirectionDose()
        super().__init__({arm: deepcopy(original) for arm in ARMS})


class FrozenDirectionDose(nn.Module):
    def __init__(self, parent, aperture, heads):
        super().__init__()
        self.parent = parent
        self.aperture = aperture
        self.heads = heads

    def forward(self, *terms):
        controls = self.parent(*terms)
        inputs, _ = shape_inputs(self.aperture, terms, controls, compact=True)
        more = (controls[-1] + head(self.aperture, inputs, terms[3])[0] for head in self.heads.values())
        return (*controls, *more)


@torch.no_grad()
def example(aperture, parent, terms, exact):
    controls = parent(*terms)
    inputs, base = shape_inputs(aperture, terms, controls, compact=True)
    _, _, _, budget, active, gains, _, _ = inputs
    target = aperture.aperture(exact)
    teacher = native_edit(aperture, restrict(target - base, gains, budget, active), terms[3])
    return inputs, base, terms[3], target, teacher


def local_alignment(estimate, target):
    p, t = (tile_coordinates(wave) for wave in (estimate, target))
    energy = t.square().sum(-1)
    numerator = (p * t).sum(-1)
    denominator = ((p.square().sum(-1) + .04 * energy + 1e-7) * energy.clamp_min(1e-7)).sqrt()
    weight = energy / (energy + 1e-4)
    return ((numerator / denominator) * weight).sum((-2, -1)) / weight.sum((-2, -1)).clamp_min(1e-6)


@torch.no_grad()
def ideal_dose(direction, teacher):
    axis, wanted = (wave.unflatten(-1, (-1, CHIRP_POINTS)) for wave in (direction, teacher))
    moment = (axis.conj() * wanted).real.sum(-1)
    energy = axis.abs().square().sum(-1)
    weight = energy / (energy + 1e-4)
    return (moment / energy.clamp_min(1e-10)).clamp(0., 1.), weight


def objective(aperture, base, target, teacher, estimate, maximum, dose, inputs, arm):
    result = risk(base, aperture.aperture(estimate), target)
    if arm == 'waveform':
        return result
    maximum_aperture, wanted = (aperture.aperture(wave) for wave in (maximum, teacher))
    score = local_alignment(maximum_aperture, wanted)
    if arm == 'feasible_outside':
        outside = tuple(drop_span(wave, inputs[-1]) for wave in (maximum_aperture, wanted))
        score = .5 * (score + local_alignment(*outside))
    active = inputs[4]
    angular = ((1. - score) * active).sum() / active.sum().clamp_min(1.)
    fraction, weight = ideal_dose(maximum, teacher)
    scale = (F.smooth_l1_loss(dose, fraction, reduction='none', beta=.15) * weight).sum()
    return result + .25 * angular + .15 * scale / weight.sum().clamp_min(1e-8)


@torch.no_grad()
def diagnostic(aperture, heads, inputs, base, removed, target, teacher):
    expected = aperture.aperture(teacher)
    expected_out = drop_span(expected, inputs[-1])
    expected_norm = teacher.norm(dim=-1)
    zero = torch.zeros_like(power(base))
    rows = [torch.stack((power(base - target), zero, zero, zero, zero), dim=-1)]
    for arm in ARMS:
        edit, _, dose = heads[arm](aperture, inputs, removed)
        actual = aperture.aperture(edit)
        outside = drop_span(actual, inputs[-1])
        relative = torch.where(expected_norm > 1e-8, edit.norm(dim=-1) / expected_norm.clamp_min(1e-8), 0.)
        rows.append(torch.stack((power(base + actual - target), local_alignment(actual, expected),
                                 local_alignment(outside, expected_out), relative,
                                 dose.mean(-1) * inputs[4]), dim=-1))
    return torch.stack(rows, dim=1)


def fit(rt):
    root, source = (Path(rt[key]) for key in ('run_root', 'source_root'))
    contract = source_contract(source)
    data, receivers, ids, _ = source_role(source, contract, 'U_s')
    head, threshold = exact_shape_parent(rt, contract)
    head.requires_grad_(False)
    dura = dura_model(Path(rt['dura_parent']), contract, DEVICE).eval().requires_grad_(False)
    frontend, _ = source_tools(rt, DEVICE)
    aperture = ApertureLift(frontend).to(DEVICE)
    parent = parent_model(rt, contract)
    panels, heldout, _ = exact_panels(receivers, private=True)
    torch.manual_seed(SEED)
    heads = Heads().to(DEVICE)
    batches = partial(source_batches, dura, head, threshold, data, ids, receivers, namespace=NAMESPACE)
    cache = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        terms, exact = next(batches(VIEWS[-1], panels[-1, :BATCH], pool))
        inputs, base, removed, target, teacher = example(aperture, parent, terms, exact)
        if not inputs[4].any() or not teacher.abs().any() or not teacher.isfinite().all():
            raise ValueError('A finite, active and realizable source teacher is required')
        for arm in ARMS:
            edit, maximum, dose = heads[arm](aperture, inputs, removed)
            off = (*inputs[:4], torch.zeros_like(inputs[4]), *inputs[5:])
            bypass, _, _ = heads[arm](aperture, off, removed)
            value = objective(aperture, base, target, teacher, edit, maximum, dose, inputs, arm)
            parameters = (heads[arm].field.output.weight, heads[arm].dose[-1].weight)
            gradients = torch.autograd.grad(value, parameters)
            if bypass.any() or any(not grad.isfinite().all() or not grad.abs().any() for grad in gradients):
                raise ValueError(f'Missing R31 native bypass or real-source dose/direction gradient for {arm}')
        write(root / 'smoke.json', dict(status='PASS', source_role='U_s', R89_bypass=True,
              native_teacher=True, two_gradients=True, F_reads=0, target_reads=0))
        print('R31_DIRECTION_DOSE_SMOKE PASS', flush=True)
        for scene, rows in zip(VIEWS, panels, strict=True):
            examples = []
            for terms, exact in batches(scene, rows, pool):
                inputs, base, removed, target, teacher = example(aperture, parent, terms, exact)
                examples.append(tuple(item.cpu() for item in (*inputs, base, removed, target, teacher)))
            cache.append(tuple(torch.cat(column) for column in zip(*examples, strict=True)))
            print('R31_DIRECTION_DOSE_CACHE', scene, len(rows), flush=True)

    rng = np.random.default_rng(PRIVATE_PANEL_SEED + 94)
    optimizers = {name: torch.optim.AdamW(arm.parameters(), lr=1e-4, weight_decay=1e-4)
                  for name, arm in heads.items()}
    for step in range(1, STEPS + 1):
        columns = cache[(step - 1) % len(VIEWS)]
        index = torch.tensor(rng.choice(len(columns[0]), BATCH, replace=False).tolist(), dtype=torch.long)
        *inputs, base, removed, target, teacher = (item[index].to(DEVICE) for item in columns)
        step_loss = {}
        for arm, optimizer in optimizers.items():
            optimizer.zero_grad(set_to_none=True)
            edit, maximum, dose = heads[arm](aperture, inputs, removed)
            value = objective(aperture, base, target, teacher, edit, maximum, dose, inputs, arm)
            value.backward()
            nn.utils.clip_grad_norm_(heads[arm].parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            step_loss[arm] = float(value.detach())
        if step <= 2 or step % 512 == 0:
            print('R31_DIRECTION_DOSE_UPDATE', step, step_loss, flush=True)
    del cache
    with (root / FIT_FILE).open('xb') as stream:
        torch.save(heads.state_dict(), stream)
    heads.eval().requires_grad_(False)
    evidence = {}
    with torch.no_grad(), ThreadPoolExecutor(max_workers=6) as pool:
        for scene in (VIEWS[0], VIEWS[1], VIEWS[-1]):
            samples = [diagnostic(aperture, heads, *example(aperture, parent, terms, exact)).cpu()
                       for terms, exact in batches(scene, heldout, pool)]
            rows = torch.cat(samples)
            if not rows.isfinite().all():
                raise ValueError('Nonfinite source U directional dose evidence')
            evidence[scene] = dict(n=len(rows), mean=rows.mean(0).tolist())
    write(root / 'source-u-holdout.json', dict(metrics=list(METRICS), modes=['r89', *ARMS],
          by_scene=evidence, target_reads=0))
    write(root / 'fit.json', dict(status='SOURCE_FROZEN', objective=OBJECTIVE, source_role='U_s',
          source_contract=contract['protocol'], parent=R31_RISK_MIX_RUN, seed=SEED, steps=STEPS,
          physical_packets=panels.size, heldout_packets=len(heldout), arms=list(ARMS),
          parameters_per_arm=sum(p.numel() for p in heads[ARMS[0]].parameters()),
          F_reads=0, TX_reads=0, V_reads=0, target_reads=0))


def frozen_direction_dose(rt, contract):
    root = Path(rt['run_root'])
    parent = parent_model(rt, contract)
    stamp, smoke = (read(root / key) for key in ('fit.json', 'smoke.json'))
    fields = ('status', 'source_role', 'objective', 'source_contract', 'parent', 'seed', 'steps', 'arms')
    expected = ('SOURCE_FROZEN', 'U_s', OBJECTIVE, contract['protocol'], R31_RISK_MIX_RUN, SEED, STEPS, list(ARMS))
    if (tuple(stamp[key] for key in fields) != expected or smoke['status'] != 'PASS'
            or not all(smoke[key] for key in ('R89_bypass', 'native_teacher', 'two_gradients'))
            or any(stamp[key] for key in ('F_reads', 'TX_reads', 'V_reads', 'target_reads'))):
        raise ValueError('Incomplete or incompatible W24 direction/dose fit')
    frontend, _ = source_tools(rt, DEVICE)
    aperture = ApertureLift(frontend).to(DEVICE)
    heads = Heads().to(DEVICE)
    heads.load_state_dict(torch.load(root / FIT_FILE, map_location=DEVICE, weights_only=True))
    return FrozenDirectionDose(parent, aperture, heads).eval().requires_grad_(False)
