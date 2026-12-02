"""Two physical posterior stages in the phase and delay coordinates of the packet."""

import torch
from torch import nn

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_action_restore.operators import Action, real_dot
from experiments.pamf_lora_main.dura_real_gain_coupled_solve import CoupledSolveRecovery, Observation, power
from experiments.pamf_lora_main.dura_real_gain_lifted_detail import ROUTING, risk_detail
from experiments.pamf_lora_main.dura_real_gain_windowed_prior import limit_norm
from experiments.pamf_reception_restore.models import Core
from experiments.pamf_restoration.models import complex_iq, pair, zero_output


WIDTHS = (12, 20, 32, 48)
STAGES = 2
CG_STEPS = 2
GAIN_LIMIT = .25
EDIT_LIMIT = .25
LIKE_LIMIT = .6
COVERAGE_FLOOR = .15
SHAPE_WEIGHT = .15
CONSISTENCY_WEIGHT = .10


def unit(z):
    magnitude = z.abs()
    return torch.where(magnitude > 1e-8, z / magnitude.clamp_min(1e-8), torch.ones_like(z))


def source_phase(reference, anchor, groups):
    """Rotate the source target into the anchor's time-tile phase coordinates."""
    c = reference.unflatten(-1, (groups, -1))
    a = anchor.unflatten(-1, (groups, -1))
    return unit((c.conj() * a).sum(-1, keepdim=True))


def coverage(action):
    """Power backprojection with the same FIR support and reflect indexing as R07."""
    energy = (power(action.main) + power(action.image)).to(action.main.dtype)
    taps = power(action.kernel).to(action.kernel.dtype)
    energy_action = Action(taps, torch.ones_like(energy), torch.zeros_like(energy))
    # Diagonal power proxy. Reflected taps that meet at a boundary can interfere.
    return energy_action.filter_adjoint(energy).real.clamp_min(0.)


def phase_complement(vector, anchor, groups):
    """Remove the infinitesimal per-tile phase component using a real inner product."""
    z = vector.unflatten(-1, (groups, -1))
    tangent = 1j * anchor.unflatten(-1, (groups, -1))
    coefficient = (tangent.conj() * z).real.sum(-1, keepdim=True)
    energy = power(tangent).sum(-1, keepdim=True).clamp_min(1e-12)
    return (z - tangent * (coefficient / energy)).flatten(1)


def projected_step(action, anchor, rhs, ratio, groups):
    """Two CG steps on the phase-complement subspace."""
    residual = direction = phase_complement(rhs, anchor, groups)
    estimate = torch.zeros_like(rhs)
    product = real_dot(residual, residual)
    for step in range(CG_STEPS):
        image = direction + ratio * phase_complement(action.adjoint(action(direction)), anchor, groups)
        rate = product / real_dot(direction, image).clamp_min(1e-20)
        estimate = estimate + rate[:, None] * direction
        if step + 1 < CG_STEPS:
            residual = residual - rate[:, None] * image
            updated = real_dot(residual, residual)
            direction = residual + (updated / product.clamp_min(1e-20))[:, None] * direction
            product = updated
    return estimate


class CoordinateGain(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(5, 24, 5, padding=2, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(24, 24, 3, padding=1, padding_mode='circular'), nn.SiLU(),
            zero_output(nn.Conv1d(24, 2, 1)),
        )

    def forward(self, anchor, evidence, logvar, groups):
        a = torch.fft.fft(anchor.unflatten(-1, (groups, -1)), norm='ortho')
        b = torch.fft.fft(evidence.unflatten(-1, (groups, -1)), norm='ortho')
        pa, pb = power(a), power(b)
        cross = a.conj() * b / (pa * pb + 1e-8).sqrt()
        noise = logvar[:, None, None].expand_as(pa)
        cues = torch.stack((pa.log1p(), pb.log1p(), cross.real, cross.imag, noise), dim=2)
        u, v = (GAIN_LIMIT * self.network(cues.flatten(0, 1)).tanh()).unflatten(0, (-1, groups)).unbind(2)
        return torch.fft.ifft(u * a + v * b, norm='ortho').flatten(1)


class CoordinatePrior(nn.Module):
    def __init__(self, groups):
        super().__init__()
        self.groups = groups
        self.stages = nn.ModuleList(Core(incoming=12, widths=WIDTHS) for _ in range(STAGES))
        self.gain = CoordinateGain()

    def forward(self, obs, action, *, use_gain):
        anchor = obs.anchor
        block = anchor.unflatten(-1, (self.groups, -1))
        gauge = unit(block.gather(-1, block.abs().argmax(-1, keepdim=True))).conj()
        support = coverage(action)
        mean_support = support.mean(-1, keepdim=True).clamp_min(1e-6)
        inverse_scale = (support + COVERAGE_FLOOR * mean_support + obs.sigma[:, None]).reciprocal()
        coverage_feature = (support / mean_support).log1p().unsqueeze(1)
        logvar = obs.sigma.log().clamp(-16., 4.) / 8.
        noise = logvar[:, None, None].expand_as(coverage_feature)
        ratio = (SCALE**2 / obs.sigma[:, None]).clamp_max(LIKE_LIMIT)

        current = anchor
        outputs = []
        for core in self.stages:
            innovation = action.adjoint(obs.received - action(current))
            backprojected = inverse_scale * innovation
            fields = (anchor, obs.coarse, current, current + backprojected, backprojected)
            aligned = [(value.unflatten(-1, (self.groups, -1)) * gauge).flatten(1) for value in fields]
            features = torch.cat((*map(pair, aligned), coverage_feature, noise), dim=1)
            learned = complex_iq(core(features)).unflatten(-1, (self.groups, -1))
            prior = SCALE * (learned * gauge.conj()).flatten(1)
            if use_gain:
                prior = prior + self.gain(anchor, backprojected, logvar, self.groups)
            rhs = anchor + prior - current + ratio * innovation
            update = projected_step(action, anchor, rhs, ratio, self.groups)
            current = anchor + limit_norm(current + update - anchor, anchor, EDIT_LIMIT)
            outputs.append(current)
        return outputs


class CoordinateRecovery(CoupledSolveRecovery):
    def __init__(self, original, anchor):
        super().__init__(original, anchor)
        self.real_prior = CoordinatePrior(8 if anchor == 'real_gain' else 1)

    def clean_anchor(self, obs):
        return obs.anchor if self.priors is None else obs.received

    def clean_solution(self, obs, action):
        return super().clean_solution(obs._replace(anchor=self.clean_anchor(obs)), action)

    def recover(self, raw, *, compare=True):
        obs, anchor = self.packet_observation(raw, return_native=True)
        action = Action(obs.kernel, obs.main, obs.image)
        native_clean = anchor if self.priors is None else raw
        clean = native_clean + (self.clean_solution(obs, action) - obs.scale * self.clean_anchor(obs))
        active = obs.severity[:, None] > self.clean_limit
        candidate = self.real_prior(obs, action, use_gain=True)[-1]
        output = torch.where(active, anchor + obs.scale * (candidate - obs.anchor), clean)
        if not compare:
            return output
        control = self.real_prior(obs, action, use_gain=False)[-1]
        ablation = torch.where(active, anchor + obs.scale * (control - obs.anchor), clean)
        dose = (output - anchor).norm(dim=-1, keepdim=True) / anchor.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return output, ablation, anchor, dose


def wave_risk(output, reference):
    energy = power(reference).mean(-1).clamp_min(1e-8)
    return power(output - reference).mean(-1) / energy + SHAPE_WEIGHT * risk_detail(output, reference)


def clean_training_loss(model, obs, clean):
    count = len(clean)
    groups = model.real_prior.groups
    clean_axis = obs.scale * model.clean_anchor(obs)
    clean_reference = clean.repeat(3, 1)
    clean_gauge = source_phase(clean_reference, clean_axis, groups)
    clean_target = (clean_reference.unflatten(-1, (groups, -1)) * clean_gauge).flatten(1)
    restored = model.clean_solution(obs, Action(obs.kernel, obs.main, obs.image))
    loss = wave_risk(restored, clean_target).unflatten(0, (3, count))
    clean_edit = power(restored[2 * count:] - clean_axis[2 * count:]).mean(-1)
    clean_edit = clean_edit / power(clean).mean(-1).clamp_min(1e-8)
    return .25 * loss[:2].mean() + loss[2].mean() + .5 * clean_edit.mean()


def training_loss(model, obs, clean):
    count = len(clean)
    groups = model.real_prior.groups
    clean_loss = clean_training_loss(model, obs, clean)
    practical = Observation(*(value[:2 * count] for value in obs))
    action = Action(practical.kernel, practical.main, practical.image)
    first, final = model.real_prior(practical, action, use_gain=True)
    source = clean.repeat(2, 1) / practical.scale
    phase = source_phase(source, practical.anchor, groups)
    target = (source.unflatten(-1, (groups, -1)) * phase).flatten(1)
    risk = (.35 * wave_risk(first, target) + wave_risk(final, target)).unflatten(0, (2, count))
    aligned = ((practical.scale * final).unflatten(-1, (groups, -1)) * phase.conj()).flatten(1)
    left, right = aligned.unflatten(0, (2, count))
    consistency = (power(left - right).mean(-1) / power(clean).mean(-1).clamp_min(1e-8)).mean()
    practical_loss = .5 * (risk.mean() + risk.amax(0).mean()) + CONSISTENCY_WEIGHT * consistency
    return clean_loss, practical_loss


def practical_probe(model):
    return (*(core.out.weight for core in model.real_prior.stages), model.real_prior.gain.network[-1].weight)
