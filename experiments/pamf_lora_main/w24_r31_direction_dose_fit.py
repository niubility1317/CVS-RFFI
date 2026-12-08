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
    CENTER, EDGE, ApertureLift, cap_packet, drop_span, native_edit, packet_norm, restrict, scale_packet,
    shape_inputs, tile_coordinates,
)
from .w24_r31_aperture_complement_fit import parent_model, power, risk
from .w24_r31_context_prior_fit import source_batches
from .w24_r31_native_evidence import ARMS as NATIVE_ARMS, CHANNELS, SIGNED_CHANNELS, NativeEvidence, inputs_for_arm
from .w24_r31_packet_direction import ARMS as PACKET_ARMS, CONTEXT_CHANNELS, PacketContext
from .w24_r31_private_direction import (
    ARMS as SPLIT_ARMS, COMPONENT_WEIGHTS, OBJECTIVE as SPLIT_OBJECTIVE, PAIR_ARMS, PAIR_OBJECTIVE,
    chirp_components, split_request,
)


STEPS = 2560
ARMS = ('waveform', 'feasible', 'feasible_outside')
FIT_FILE = 'r31-direction-dose.pt'
NAMESPACE = 'lora-r31-aperture-complement-v1'
OBJECTIVE = 'r31_lifted_direction_and_dose_v1'
NATIVE_OBJECTIVE = 'r31_lifted_direction_and_dose_native_evidence_v1'
PACKET_OBJECTIVE = 'r31_lifted_local_and_packet_direction_v1'
NATIVE_BUDGET_OBJECTIVE = 'r31_lifted_native_packet_budget_v1'
NATIVE_BUDGET_ARMS = ('native_budget_local', 'native_budget_joint')
METRICS = ('w24_error', 'full_alignment', 'outside_alignment', 'native_to_oracle_dose', 'dose_fraction')


def scale_chirps(wave, dose):
    return (wave.unflatten(-1, (-1, CHIRP_POINTS)) * dose[..., None]).flatten(-2)


class DirectionDose(nn.Module):
    def __init__(self, *, native=False, packet=False, pooled=False, split=False):
        super().__init__()
        channels = 11 + CHANNELS if native else 11
        self.context = PacketContext(channels) if packet else None
        self.pooled = pooled
        self.split = split
        self.dose_channels = channels - SIGNED_CHANNELS if native else channels
        self.field = PhaseField(channels + CONTEXT_CHANNELS if packet else channels, 4 if split else 2)
        nn.init.normal_(self.field.output.weight, std=.002)
        self.dose = nn.Sequential(nn.Linear(2 * self.dose_channels, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.dose[-1].weight)
        nn.init.constant_(self.dose[-1].bias, -3.)

    def forward(self, aperture, inputs, removed):
        features, axis, sigma, budget, active, gains, _, _ = inputs
        direction_features = features
        if self.context is not None:
            direction_features = torch.cat((features, self.context(features)), dim=2)
        parts = [self.field(piece.flatten(0, 1)).unflatten(0, axis.shape[:2])
                 for piece in direction_features.split((CENTER, EDGE, EDGE), dim=-1)]
        coordinates = torch.cat(parts, dim=-1).tanh()
        if self.split:
            proposal = split_request(coordinates)
        else:
            proposal = torch.complex(*coordinates.unbind(2))
        requested = proposal * axis * sigma
        direction = restrict(requested, gains, requested.detach().norm(dim=-1, keepdim=True), active)
        if self.pooled:
            # Keep the predicted distribution across chirps and normalize only the entire packet.
            lifted = aperture(direction)
            maximum = scale_packet(lifted, .5 * packet_norm(removed) / packet_norm(lifted).clamp_min(1e-10))
        else:
            unit = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            maximum = native_edit(aperture, unit * budget, removed)
        unsigned = features[:, :, :self.dose_channels]
        detail = torch.cat((unsigned.mean(-1), unsigned.square().mean(-1).sqrt()), dim=-1)
        dose = self.dose(detail).sigmoid().squeeze(-1)
        return scale_chirps(maximum, dose), maximum, dose


def recipe(*, native, packet, pooled, split, paired=False):
    if paired:
        return PAIR_ARMS, PAIR_OBJECTIVE
    if split:
        return SPLIT_ARMS, SPLIT_OBJECTIVE
    if pooled:
        return NATIVE_BUDGET_ARMS, NATIVE_BUDGET_OBJECTIVE
    if packet:
        return PACKET_ARMS, PACKET_OBJECTIVE
    return (NATIVE_ARMS, NATIVE_OBJECTIVE) if native else (ARMS, OBJECTIVE)


class Heads(nn.ModuleDict):
    def __init__(self, *, native=False, packet=False, pooled=False, split=False, paired=False):
        original = DirectionDose(native=native, packet=packet, pooled=pooled, split=split)
        arms, _ = recipe(native=native, packet=packet, pooled=pooled, split=split, paired=paired)
        super().__init__({arm: deepcopy(original) for arm in arms})
        if packet and not split:
            self[arms[-1]].context.cross_chirp = True


class FrozenDirectionDose(nn.Module):
    def __init__(self, parent, aperture, heads, evidence=None, *, start_at_r31=False):
        super().__init__()
        self.parent = parent
        self.aperture = aperture
        self.heads = heads
        self.evidence = evidence
        self.start_at_r31 = start_at_r31

    def forward(self, *terms):
        controls = self.parent(*terms)
        inputs, _ = direction_inputs(self.aperture, terms, controls, self.evidence, start_at_r31=self.start_at_r31)
        anchor = terms[2] if self.start_at_r31 else controls[-1]
        more = (anchor + head(self.aperture, inputs_for_arm(inputs, arm), terms[3])[0]
                for arm, head in self.heads.items())
        return (*controls, *more)


@torch.no_grad()
def direction_inputs(aperture, terms, controls, evidence, *, start_at_r31=False):
    inputs, base = shape_inputs(aperture, terms, controls, compact=True, start_at_r31=start_at_r31)
    if evidence is not None:
        extra = evidence(terms[0], controls[-1], inputs[2])
        inputs = (torch.cat((inputs[0], extra), dim=2), *inputs[1:])
    return inputs, base


@torch.no_grad()
def example(aperture, parent, terms, exact, evidence=None, *, start_at_r31=False, pooled=False):
    controls = parent(*terms)
    inputs, base = direction_inputs(aperture, terms, controls, evidence, start_at_r31=start_at_r31)
    _, _, _, budget, active, gains, _, _ = inputs
    target = aperture.aperture(exact)
    difference = target - base
    if pooled:
        requested = restrict(difference, gains, difference.norm(dim=-1, keepdim=True), active)
        teacher = cap_packet(aperture(requested), .5 * packet_norm(terms[3]))
    else:
        teacher = native_edit(aperture, restrict(difference, gains, budget, active), terms[3])
    return inputs, base, terms[3], target, teacher


def local_alignment(estimate, target):
    p, t = (tile_coordinates(wave) for wave in (estimate, target))
    energy = t.square().sum(-1)
    numerator = (p * t).sum(-1)
    denominator = ((p.square().sum(-1) + .04 * energy + 1e-7) * energy.clamp_min(1e-7)).sqrt()
    weight = energy / (energy + 1e-4)
    return ((numerator / denominator) * weight).sum((-2, -1)) / weight.sum((-2, -1)).clamp_min(1e-6)


def component_alignment(estimate, target, axis):
    predicted = chirp_components(estimate * axis.conj())
    expected = chirp_components(target * axis.conj())
    return tuple(local_alignment(p, t) for p, t in zip(predicted, expected, strict=True))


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
    if arm in COMPONENT_WEIGHTS:
        scores = component_alignment(maximum_aperture, wanted, inputs[1])
        for component_score, weight in zip(scores, COMPONENT_WEIGHTS[arm], strict=True):
            result = result + weight * ((1. - component_score) * active).sum() / active.sum().clamp_min(1.)
    fraction, weight = ideal_dose(maximum, teacher)
    scale = (F.smooth_l1_loss(dose, fraction, reduction='none', beta=.15) * weight).sum()
    return result + .25 * angular + .15 * scale / weight.sum().clamp_min(1e-8)


@torch.no_grad()
def diagnostic(aperture, heads, inputs, base, removed, target, teacher, *, split=False):
    expected = aperture.aperture(teacher)
    expected_out = drop_span(expected, inputs[-1])
    expected_norm = teacher.norm(dim=-1)
    zero = torch.zeros_like(power(base))
    extra_zeros = (zero, zero) if split else ()
    rows = [torch.stack((power(base - target), zero, zero, zero, zero, *extra_zeros), dim=-1)]
    for arm, head in heads.items():
        edit, _, dose = head(aperture, inputs_for_arm(inputs, arm), removed)
        actual = aperture.aperture(edit)
        outside = drop_span(actual, inputs[-1])
        relative = torch.where(expected_norm > 1e-8, edit.norm(dim=-1) / expected_norm.clamp_min(1e-8), 0.)
        components = component_alignment(actual, expected, inputs[1]) if split else ()
        rows.append(torch.stack((power(base + actual - target), local_alignment(actual, expected),
                                 local_alignment(outside, expected_out), relative, dose.mean(-1) * inputs[4],
                                 *components), dim=-1))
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
    native = rt.get('r31_native_evidence', False)
    packet = rt.get('r31_packet_direction', False)
    pooled = rt.get('r31_native_budget', False)
    split = rt.get('r31_split_direction', False)
    native_cues = NativeEvidence(frontend).to(DEVICE) if native else None
    parent = parent_model(rt, contract)
    panels, heldout, _ = exact_panels(receivers, private=True)
    torch.manual_seed(SEED)
    heads = Heads(native=native, packet=packet, pooled=pooled, split=split).to(DEVICE)
    batches = partial(source_batches, dura, head, threshold, data, ids, receivers, namespace=NAMESPACE)
    build_example = partial(example, aperture, parent, evidence=native_cues, start_at_r31=packet, pooled=pooled)
    cache = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        terms, exact = next(batches(VIEWS[-1], panels[-1, :BATCH], pool))
        inputs, base, removed, target, teacher = build_example(terms, exact)
        if not inputs[4].any() or not teacher.abs().any() or not teacher.isfinite().all():
            raise ValueError('A finite, active and realizable source teacher is required')
        if native:
            hidden = native_cues.invisible(terms[0])
            visible_error = aperture.aperture(hidden).abs().max()
            signed = inputs[0][:, :, -SIGNED_CHANNELS:]
            if visible_error > 3e-6 * terms[0].abs().amax().clamp_min(1.) or not signed.any():
                raise ValueError('Expected active native IQ evidence with no W24 component')
        for arm, learner in heads.items():
            model_inputs = inputs_for_arm(inputs, arm)
            edit, maximum, dose = learner(aperture, model_inputs, removed)
            off = (*model_inputs[:4], torch.zeros_like(model_inputs[4]), *model_inputs[5:])
            bypass, _, _ = heads[arm](aperture, off, removed)
            value = objective(aperture, base, target, teacher, edit, maximum, dose, inputs, arm)
            parameters = (heads[arm].field.output.weight, heads[arm].dose[-1].weight)
            if packet:
                parameters += (learner.context.attention.in_proj_weight,)
            gradients = torch.autograd.grad(value, parameters)
            if bypass.any() or any(not grad.isfinite().all() or not grad.abs().any() for grad in gradients):
                raise ValueError(f'Missing R31 native bypass or real-source dose/direction gradient for {arm}')
        write(root / 'smoke.json', dict(status='PASS', source_role='U_s', R89_bypass=True,
              native_teacher=True, two_gradients=True, native_evidence=native, packet_direction=packet,
              native_budget=pooled, split_direction=split, F_reads=0, target_reads=0))
        print('R31_DIRECTION_DOSE_SMOKE PASS', flush=True)
        for scene, rows in zip(VIEWS, panels, strict=True):
            examples = []
            for terms, exact in batches(scene, rows, pool):
                inputs, base, removed, target, teacher = build_example(terms, exact)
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
            edit, maximum, dose = heads[arm](aperture, inputs_for_arm(inputs, arm), removed)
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
            samples = [diagnostic(aperture, heads, *build_example(terms, exact), split=split).cpu()
                       for terms, exact in batches(scene, heldout, pool)]
            rows = torch.cat(samples)
            if not rows.isfinite().all():
                raise ValueError('Nonfinite source U directional dose evidence')
            evidence[scene] = dict(n=len(rows), mean=rows.mean(0).tolist())
    metrics = (*METRICS, 'common_alignment', 'private_alignment') if split else METRICS
    write(root / 'source-u-holdout.json', dict(metrics=list(metrics), modes=['r31' if packet else 'r89', *heads],
          by_scene=evidence, target_reads=0))
    _, loss_name = recipe(native=native, packet=packet, pooled=pooled, split=split)
    write(root / 'fit.json', dict(status='SOURCE_FROZEN', objective=loss_name, source_role='U_s',
          source_contract=contract['protocol'], parent=R31_RISK_MIX_RUN, seed=SEED, steps=STEPS,
          physical_packets=panels.size, heldout_packets=len(heldout), arms=list(heads),
          parameters_per_arm=sum(p.numel() for p in next(iter(heads.values())).parameters()),
          F_reads=0, TX_reads=0, V_reads=0, target_reads=0))


def frozen_direction_dose(rt, contract):
    root = Path(rt['run_root'])
    parent = parent_model(rt, contract)
    stamp, smoke = (read(root / key) for key in ('fit.json', 'smoke.json'))
    fields = ('status', 'source_role', 'objective', 'source_contract', 'parent', 'seed', 'steps', 'arms')
    native = rt.get('r31_native_evidence', False)
    packet = rt.get('r31_packet_direction', False)
    pooled = rt.get('r31_native_budget', False)
    split = rt.get('r31_split_direction', False)
    paired = rt.get('r31_paired_private', False)
    arms, loss_name = recipe(native=native, packet=packet, pooled=pooled, split=split, paired=paired)
    expected = ('SOURCE_FROZEN', 'U_s', loss_name,
                contract['protocol'], R31_RISK_MIX_RUN, SEED, STEPS, list(arms))
    if (tuple(stamp[key] for key in fields) != expected or smoke['status'] != 'PASS'
            or not all(smoke[key] for key in ('R89_bypass', 'native_teacher', 'two_gradients'))
            or smoke.get('native_evidence', False) != native
            or smoke.get('packet_direction', False) != packet
            or smoke.get('native_budget', False) != pooled
            or smoke.get('split_direction', False) != split
            or smoke.get('paired_private', False) != paired
            or (paired and stamp.get('views_per_packet') != 2)
            or any(stamp[key] for key in ('F_reads', 'TX_reads', 'V_reads', 'target_reads'))):
        raise ValueError('Incomplete or incompatible W24 direction/dose fit')
    frontend, _ = source_tools(rt, DEVICE)
    aperture = ApertureLift(frontend).to(DEVICE)
    heads = Heads(native=native, packet=packet, pooled=pooled, split=split, paired=paired).to(DEVICE)
    heads.load_state_dict(torch.load(root / FIT_FILE, map_location=DEVICE, weights_only=True))
    evidence = NativeEvidence(frontend).to(DEVICE) if native else None
    return FrozenDirectionDose(parent, aperture, heads, evidence, start_at_r31=packet).eval().requires_grad_(False)
