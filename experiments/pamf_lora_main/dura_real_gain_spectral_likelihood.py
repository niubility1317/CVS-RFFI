"""Learn a positive spectral observation precision inside the native DURA stages."""

from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_action_restore.operators import Action, real_dot
from experiments.pamf_lora_main.dura_real_gain_coordinate_prior import (
    CoordinateRecovery, WIDTHS, clean_training_loss, phase_complement, source_phase, unit, wave_risk,
)
from experiments.pamf_lora_main.dura_real_gain_coupled_solve import Observation, power
from experiments.pamf_lora_main.dura_real_gain_windowed_prior import limit_norm
from experiments.pamf_reception_restore.models import Core
from experiments.pamf_restoration.models import complex_iq, pair, zero_output


BANDS = 16
STAGES = 3
CG_STEPS = 2
MAX_LOG_PRECISION = math.log(4.)
SOURCE_PRECISION_WEIGHT = .10
CONSISTENCY_WEIGHT = .10
STAGE_WEIGHTS = (.15, .30, 1.)
LORA_RATIO_CAP = .18
LORA_EDIT_CAP = .10
LORA_PRIOR_LR = 7e-4
WISIG_PRIOR_LR = 1.2e-4
PRECISION_LR = 7e-4


def band_power(spectrum):
    return power(spectrum).unflatten(-1, (BANDS, -1)).mean(-1)


def whiten(value, weight):
    if weight is None:
        return value
    return torch.fft.ifft(weight * torch.fft.fft(value, norm='ortho'), norm='ortho')


def normal_delta(rhs, apply):
    current = torch.zeros_like(rhs)
    residual = direction = rhs
    product = real_dot(residual, residual)
    for step in range(CG_STEPS):
        image = apply(direction)
        alpha = product / real_dot(direction, image).clamp_min(1e-20)
        current = current + alpha[:, None] * direction
        if step + 1 < CG_STEPS:
            residual = residual - alpha[:, None] * image
            new_product = real_dot(residual, residual)
            direction = residual + (new_product / product.clamp_min(1e-20))[:, None] * direction
            product = new_product
    return current


class SpectralPrecision(nn.Module):
    """Real positive modulation of the received-domain likelihood."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(5, 24, 5, padding=2, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(24, 24, 3, padding=1, padding_mode='circular'), nn.SiLU(),
            zero_output(nn.Conv1d(24, 1, 1)),
        )

    def forward(self, observed, forecast, variance):
        y, prediction = torch.fft.fft(torch.stack((observed, forecast), dim=1), norm='ortho').unbind(1)
        measured, predicted, residual = (band_power(x) for x in (y, prediction, y - prediction))
        scale = measured.mean(-1, keepdim=True).clamp_min(1e-8)
        cross = (y.conj() * prediction).real.unflatten(-1, (BANDS, -1)).mean(-1)
        coherence = (cross / (measured * predicted + 1e-12).sqrt()).clamp(-1., 1.)
        logvar = (variance.log() / 8.).clamp(-2., .5)
        fields = ([(value / scale).log1p() for value in (measured, predicted, residual)]
                  + [coherence, logvar[:, None].expand_as(coherence)])
        logits = MAX_LOG_PRECISION * self.network(torch.stack(fields, dim=1)).squeeze(1).tanh()
        log_precision = logits - logits.exp().mean(-1, keepdim=True).log()
        frequency = log_precision.exp().repeat_interleave(observed.shape[-1] // BANDS, dim=-1)
        return frequency, log_precision


class SpectralLikelihoodPrior(nn.Module):
    def __init__(self, reference_priors):
        super().__init__()
        self.groups = 8 if reference_priors is None else 1
        self.precision = SpectralPrecision()
        self.stages = (nn.ModuleList(Core(incoming=9, widths=WIDTHS) for _ in range(STAGES))
                       if reference_priors is None else deepcopy(reference_priors).requires_grad_(True))

    def forward(self, obs, action, *, use_gain):
        lora = self.groups == 8
        base = obs.anchor if lora else obs.coarse
        current = base
        base_prediction = action(base)
        if use_gain:
            precision, log_precision = self.precision(obs.received, base_prediction, obs.sigma)
        else:
            precision, log_precision = None, None
        ratio = SCALE**2 / obs.sigma[:, None]
        if lora:
            ratio = ratio.clamp_max(LORA_RATIO_CAP)
            blocks = base.unflatten(-1, (self.groups, -1))
            gauge = unit(blocks.gather(-1, blocks.abs().argmax(-1, keepdim=True))).conj()
        logvar = (obs.sigma.log().clamp(-16., 4.) / 8.)[:, None, None].expand(-1, 1, base.shape[-1])

        def back(value):
            result = action.adjoint(whiten(value, precision))
            return phase_complement(result, base, self.groups) if lora else result

        def aligned(value, phase):
            return (value.unflatten(-1, (self.groups, -1)) * phase).flatten(1)

        outputs = []
        prediction = base_prediction
        for index, stage in enumerate(self.stages):
            innovation = back(obs.received - prediction)
            hint = innovation / (power(innovation).mean(-1, keepdim=True) / 2. + 1e-6).sqrt()
            fields = (obs.received, base, current, hint)
            if lora:
                fields = tuple(aligned(value, gauge) for value in fields)
            center_delta = SCALE * complex_iq(stage(torch.cat((*map(pair, fields), logvar), dim=1)))
            if lora:
                center_delta = aligned(center_delta, gauge.conj())
            center = base + center_delta
            rhs = center - current + ratio * innovation
            if lora:
                rhs = phase_complement(rhs, base, self.groups)
            delta = normal_delta(rhs, lambda direction: direction + ratio * back(action(direction)))
            current = current + delta
            if lora:
                current = base + limit_norm(current - base, base, LORA_EDIT_CAP)
            outputs.append(current)
            if index + 1 < STAGES:
                prediction = action(current)
        return outputs, log_precision


class SpectralLikelihoodRecovery(CoordinateRecovery):
    def __init__(self, original, anchor):
        super().__init__(original, anchor)
        self.real_prior = SpectralLikelihoodPrior(self.priors)

    def recover(self, raw, *, compare=True):
        obs, anchor = self.packet_observation(raw, return_native=True)
        action = Action(obs.kernel, obs.main, obs.image)
        native_clean = anchor if self.priors is None else raw
        clean = native_clean + (self.clean_solution(obs, action) - obs.scale * self.clean_anchor(obs))
        active = obs.severity[:, None] > self.clean_limit
        trajectory, _ = self.real_prior(obs, action, use_gain=True)
        output = torch.where(active, anchor + obs.scale * (trajectory[-1] - obs.anchor), clean)
        if not compare:
            return output
        reference, _ = self.real_prior(obs, action, use_gain=False)
        control = torch.where(active, anchor + obs.scale * (reference[-1] - obs.anchor), clean)
        dose = (output - anchor).norm(dim=-1, keepdim=True) / anchor.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return output, control, anchor, dose


@torch.no_grad()
def source_precision(observed, predicted):
    residual = band_power(torch.fft.fft(observed - predicted, norm='ortho'))
    log_noise = residual.clamp_min(1e-7).log()
    logits = (log_noise.mean(-1, keepdim=True) - log_noise).clamp(-MAX_LOG_PRECISION, MAX_LOG_PRECISION)
    return logits - logits.exp().mean(-1, keepdim=True).log()


def training_loss(model, obs, clean):
    count = len(clean)
    prior = model.real_prior
    clean_loss = clean_training_loss(model, obs, clean)
    practical = Observation(*(value[:2 * count] for value in obs))
    action = Action(practical.kernel, practical.main, practical.image)
    outputs, log_precision = prior(practical, action, use_gain=True)
    reference = clean.repeat(2, 1) / practical.scale
    if prior.groups == 1:
        target = reference
        final = outputs[-1]
    else:
        phase = source_phase(reference, practical.anchor, prior.groups)
        target = (reference.unflatten(-1, (prior.groups, -1)) * phase).flatten(1)
        final = (outputs[-1].unflatten(-1, (prior.groups, -1)) * phase.conj()).flatten(1)
    risk = sum(weight * wave_risk(stage, target) for weight, stage in zip(STAGE_WEIGHTS, outputs, strict=True))
    paired = risk.unflatten(0, (2, count))
    left, right = (practical.scale * final).unflatten(0, (2, count))
    consistency = (power(left - right).mean(-1) / power(clean).mean(-1).clamp_min(1e-8)).mean()
    precision_loss = F.smooth_l1_loss(log_precision, source_precision(practical.received, action(target)))
    return clean_loss, .5 * (paired.mean() + paired.amax(0).mean()) + CONSISTENCY_WEIGHT * consistency + SOURCE_PRECISION_WEIGHT * precision_loss


def practical_probe(model):
    prior = model.real_prior
    return (*(stage.out.weight for stage in prior.stages), prior.precision.network[-1].weight)


def prior_parameter_groups(model):
    prior = model.real_prior
    rate = LORA_PRIOR_LR if prior.groups == 8 else WISIG_PRIOR_LR
    return [dict(params=list(prior.stages.parameters()), lr=rate),
            dict(params=list(prior.precision.parameters()), lr=PRECISION_LR)]
