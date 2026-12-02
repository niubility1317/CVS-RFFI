"""Use the conjugate-frequency coupling of R07 in a native two-stage MAP solve."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_action_restore.operators import Action, real_dot
from experiments.pamf_lora_main.dura_real_gain_lifted_detail import (
    ROUTING, LiftedRecovery, risk_detail, source_loss,
)
from experiments.pamf_lora_main.dura_real_gain_unified_spectral_precision import rms
from experiments.pamf_restoration.models import complex_iq, pair, zero_output


BANDS = 32
STAGES = 2
CG_STEPS = 2
MAX_GAIN = .35
PHASE_WEIGHT = .25
PAIR_WEIGHT = .15


class Observation(NamedTuple):
    scale: torch.Tensor
    received: torch.Tensor
    coarse: torch.Tensor
    local: torch.Tensor
    anchor: torch.Tensor
    sigma: torch.Tensor
    severity: torch.Tensor
    kernel: torch.Tensor
    main: torch.Tensor
    image: torch.Tensor


def mirror(spectrum):
    return spectrum.flip(-1).roll(1, dims=-1)


def power(value):
    return value.real.square() + value.imag.square()


class FrequencyNormal:
    """Positive block inverse for the circular, averaged version of the R07 action."""

    def __init__(self, action, regularization):
        response = torch.fft.fft(action.kernel, n=action.main.shape[-1])
        main = action.main.mean(-1, keepdim=True) * response
        image = action.image.mean(-1, keepdim=True) * mirror(response).conj()
        reverse_image = mirror(image).conj()
        reverse_main = mirror(main).conj()
        first = power(main) + power(reverse_image)
        second = power(image) + power(reverse_main)
        penalty = regularization.clamp_min(1e-6)
        determinant = power(main * reverse_main - image * reverse_image)
        determinant = determinant + penalty * (first + second + penalty)
        self.diagonal = (first + penalty).reciprocal()
        self.weight = (second + penalty) / determinant
        self.cross = -(main.conj() * image + reverse_image.conj() * reverse_main) / determinant

    def apply(self, residual, *, coupled):
        frequency = torch.fft.fft(residual, norm='ortho')
        if coupled:
            update = self.weight * frequency + self.cross * mirror(frequency).conj()
        else:
            update = self.diagonal * frequency
        return torch.fft.ifft(update, norm='ortho')


def solve(action, normal, innovation, center, current, regularization, *, coupled):
    """Use the full reflect-boundary normal equation for each CG direction."""
    residual = innovation - regularization * (current - center)
    direction = normal.apply(residual, coupled=coupled)
    product = real_dot(residual, direction).clamp_min(0.)
    for index in range(CG_STEPS):
        image = action.adjoint(action(direction)) + regularization * direction
        step = product / real_dot(direction, image).clamp_min(1e-18)
        current = current + step[:, None] * direction
        if index + 1 < CG_STEPS:
            residual = residual - step[:, None] * image
            preconditioned = normal.apply(residual, coupled=coupled)
            next_product = real_dot(residual, preconditioned).clamp_min(0.)
            direction = preconditioned + (next_product / product.clamp_min(1e-18))[:, None] * direction
            product = next_product
    return current


class RealPrior(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(12, 32, 5, padding=2, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(32, 32, 3, padding=1, padding_mode='circular'), nn.SiLU(),
            zero_output(nn.Conv1d(32, 6, 1)),
        )

    def forward(self, obs, current, innovation):
        anchor = obs.anchor
        residual = innovation * (rms(anchor) / rms(innovation))
        fields = (anchor, obs.received - anchor, obs.coarse - anchor, obs.local - anchor,
                  residual, current - anchor)
        spectrum = torch.fft.fftshift(torch.fft.fft(torch.stack(fields, dim=1), norm='ortho'), dim=-1)
        size = anchor.shape[-1]
        pooled_power = F.avg_pool1d(power(spectrum), size // BANDS)
        scale = pooled_power[:, :1].mean(-1, keepdim=True).clamp_min(1e-10)
        spectrum_cross = (spectrum[:, :1].conj() * spectrum[:, 1:]).real
        coherence = F.avg_pool1d(spectrum_cross, size // BANDS)
        coherence = coherence / (pooled_power[:, :1] * pooled_power[:, 1:]).clamp_min(1e-20).sqrt()
        severity = (obs.severity[:, None, None] / 8).clamp(-3, 2).expand(-1, 1, BANDS)
        inputs = torch.cat(((pooled_power / scale).log1p(), coherence.clamp(-1, 1), severity), dim=1)
        gain = MAX_GAIN * F.interpolate(self.network(inputs), size=size, mode='linear', align_corners=False).tanh()
        update = torch.fft.ifft(torch.fft.ifftshift((gain * spectrum).sum(1), dim=-1), norm='ortho')
        return anchor + update


@torch.no_grad()
def packet_observation(model, raw, *, return_native=False):
    scale, observed, received, coarse, action, sigma, severity = model.observation(raw)
    native_local, _ = model.packet(raw)
    local = native_local / scale
    anchor = local if model.priors is None else model.posterior(observed, received, coarse, action, sigma)
    context = Observation(scale, observed, complex_iq(coarse), local, anchor, sigma, severity,
                          action.kernel, action.main, action.image)
    if return_native:
        native_anchor = native_local if model.priors is None else scale*anchor
        return context,native_anchor
    return context


class CoupledSolveRecovery(LiftedRecovery):
    packet_observation = packet_observation

    def __init__(self, original, anchor):
        super().__init__(original, anchor)
        self.real_prior = RealPrior()

    def clean_solution(self, obs, action):
        innovation = action.adjoint(obs.received - action(obs.anchor))
        scale = obs.scale
        raw, local, anchor, coarse, adjoint = (
            scale * x for x in (obs.received, obs.local, obs.anchor, obs.coarse, innovation)
        )
        features, anchor, factor, limit, _ = self.detail_cues(raw, local, anchor, coarse, adjoint, obs.severity)
        return self.correct(features, anchor, factor, limit)

    def practical_solution(self, obs, action, *, coupled):
        regularization = obs.sigma[:, None] / SCALE**2
        normal = FrequencyNormal(action, regularization)
        current = obs.anchor
        for _ in range(STAGES):
            innovation = action.adjoint(obs.received - action(current))
            center = self.real_prior(obs, current, innovation)
            current = solve(action, normal, innovation, center, current, regularization, coupled=coupled)
        return obs.scale * current

    def recover(self, raw, *, compare=True):
        obs = self.packet_observation(raw)
        action = Action(obs.kernel, obs.main, obs.image)
        clean = self.clean_solution(obs, action)
        coupled = self.practical_solution(obs, action, coupled=True)
        use_practical = obs.severity[:, None] > self.clean_limit
        output = torch.where(use_practical, coupled, clean)
        if not compare:
            return output
        diagonal = self.practical_solution(obs, action, coupled=False)
        ablation = torch.where(use_practical, diagonal, clean)
        anchor = obs.scale * obs.anchor
        dose = (output - anchor).norm(dim=-1, keepdim=True) / anchor.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return output, ablation, anchor, dose

    def forward(self, received, *, return_parts=False, routing=ROUTING):
        if return_parts:
            return super().forward(received, return_parts=True, routing=routing)
        paired = self.priors is not None
        shape = (2, 256) if paired else (8192,)
        dtype = torch.float32 if paired else torch.complex64
        if received.shape[1:] != shape or received.dtype != dtype or not len(received) or routing != ROUTING:
            raise ValueError('Expected a nonempty native batch and the registered readout')
        output = self.recover(complex_iq(received) if paired else received, compare=False)
        return pair(output) if paired else output


def training_loss(model, obs, clean):
    full = Action(obs.kernel, obs.main, obs.image)
    intact = model.clean_solution(obs, full).unflatten(0, (3, len(clean)))
    anchors = (obs.scale * obs.anchor).unflatten(0, (3, len(clean)))
    clean_objective = source_loss(intact, clean, anchors)
    practical = Observation(*(x[:2 * len(clean)] for x in obs))
    action = Action(practical.kernel, practical.main, practical.image)
    output = model.practical_solution(practical, action, coupled=True).unflatten(0, (2, len(clean)))
    goal = clean.expand_as(output)
    size = rms(clean).square().squeeze(-1)
    waveform = power(output - goal).mean(-1) / size
    curvature = risk_detail(output.flatten(0, 1), goal.flatten(0, 1)).unflatten(0, (2, len(clean)))
    risk = waveform + PHASE_WEIGHT * curvature
    disagreement = power(output[0] - output[1]).mean(-1) / size
    practical_objective = .5 * (risk.mean() + risk.amax(0).mean()) + PAIR_WEIGHT * disagreement.mean()
    return clean_objective, practical_objective
