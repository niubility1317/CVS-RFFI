"""Fit the R07 action and real spectral DURA priors on registered source pairs."""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_action_restore.models import KERNEL_LENGTH, SCALE
from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main.dura_real_gain_coordinate_prior import clean_training_loss, source_phase, wave_risk
from experiments.pamf_lora_main.dura_real_gain_coupled_solve import Observation, power
from experiments.pamf_lora_main.dura_real_gain_spectral_likelihood import (
    CONSISTENCY_WEIGHT, SOURCE_PRECISION_WEIGHT, STAGE_WEIGHTS, SpectralLikelihoodPrior,
    SpectralLikelihoodRecovery, prior_parameter_groups as spectral_groups, source_precision,
)
from experiments.pamf_restoration.models import complex_iq, pair, zero_output


KERNEL_EDIT = .22
MAIN_LOG_EDIT = .25
MAIN_PHASE_EDIT = .35
IMAGE_EDIT = .12
LOG_VARIANCE_EDIT = 1.25
PROJECTION_LOSS = .30
VARIANCE_LOSS = .04
ACTION_LR = 3e-4


class ActionAdjustment(nn.Module):
    """Bounded packetwise corrections to the legal R07 action components."""

    def __init__(self, lora):
        super().__init__()
        self.feature = nn.Sequential(nn.Conv1d(7, 24, 7, padding=3), nn.SiLU(),
                                     nn.Conv1d(24, 24, 9, padding=4), nn.SiLU())
        self.local = zero_output(nn.Conv1d(24, 4, 1))
        self.global_parameters = zero_output(nn.Linear(24, 2 * KERNEL_LENGTH + 1))
        self.coarse = None if lora else nn.Sequential(
            nn.Conv1d(5, 24, 7, padding=3), nn.SiLU(), zero_output(nn.Conv1d(24, 2, 1)))

    def forward(self, obs, action):
        prediction = action(obs.coarse)
        residual = obs.received - prediction
        noise = (obs.sigma.log().clamp(-16., 4.) / 8.)[:, None, None].expand(-1, 1, obs.received.shape[-1])
        feat = self.feature(torch.cat((pair(obs.received), pair(prediction), pair(residual), noise), dim=1))
        a, p, i, q = self.local(feat).tanh().unbind(1)
        main = action.main * torch.polar((MAIN_LOG_EDIT * a).exp(), MAIN_PHASE_EDIT * p)
        image = action.image + IMAGE_EDIT * torch.complex(i, q)
        global_parameters = self.global_parameters(feat.mean(-1)).tanh()
        real, imag, variance = global_parameters.split((KERNEL_LENGTH, KERNEL_LENGTH, 1), dim=-1)
        perturbation = (KERNEL_EDIT / (2 * KERNEL_LENGTH)**.5) * torch.complex(real, imag)
        initial_kernel = action.kernel
        kernel = initial_kernel + perturbation
        kernel = kernel * (initial_kernel.norm(dim=1, keepdim=True) / kernel.norm(dim=1, keepdim=True).clamp_min(1e-8))
        sigma = obs.sigma * (LOG_VARIANCE_EDIT * variance.squeeze(1)).exp()
        if self.coarse is None:
            coarse = obs.coarse
        else:
            evidence = action.adjoint(residual)
            coarse = obs.coarse + SCALE * complex_iq(self.coarse(torch.cat((pair(obs.coarse),
                                                                           pair(evidence), noise), dim=1)))
        return obs._replace(coarse=coarse, sigma=sigma), Action(kernel, main, image)


class JointActionPrior(SpectralLikelihoodPrior):
    def __init__(self, prior):
        super().__init__(prior)
        self.adjustment = ActionAdjustment(self.groups == 8)

    def solve(self, obs, action, *, adapted):
        if adapted:
            obs, action = self.adjustment(obs, action)
        outputs, log_precision = super().forward(obs, action, use_gain=True)
        return outputs, log_precision, obs, action


class JointActionRecovery(SpectralLikelihoodRecovery):
    def __init__(self, original, anchor):
        super().__init__(original, anchor)
        self.real_prior = JointActionPrior(self.priors)

    def recover(self, raw, *, compare=True):
        obs, anchor = self.packet_observation(raw, return_native=True)
        action = Action(obs.kernel, obs.main, obs.image)
        clean_base = anchor if self.priors is None else raw
        clean = clean_base + (self.clean_solution(obs, action) - obs.scale * self.clean_anchor(obs))
        practical = obs.severity[:, None] > self.clean_limit
        solution, _, _, _ = self.real_prior.solve(obs, action, adapted=True)
        output = torch.where(practical, anchor + obs.scale * (solution[-1] - obs.anchor), clean)
        if not compare:
            return output
        standard, _, _, _ = self.real_prior.solve(obs, action, adapted=False)
        control = torch.where(practical, anchor + obs.scale * (standard[-1] - obs.anchor), clean)
        dose = (output - anchor).norm(dim=-1, keepdim=True) / anchor.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return output, control, anchor, dose


def training_loss(model, obs, clean):
    count = len(clean)
    prior = model.real_prior
    practical = Observation(*(x[:2 * count] for x in obs))
    original = Action(practical.kernel, practical.main, practical.image)
    values, log_precision, adjusted, action = prior.solve(practical, original, adapted=True)
    source = clean.repeat(2, 1) / practical.scale
    final = values[-1]
    if prior.groups == 8:
        phase = source_phase(source, practical.anchor, prior.groups)
        target = (source.unflatten(-1, (prior.groups, -1)) * phase).flatten(1)
        canonical = (final.unflatten(-1, (prior.groups, -1)) * phase.conj()).flatten(1)
    else:
        target, canonical = source, final
    risk = sum(weight * wave_risk(stage, target) for weight, stage in zip(STAGE_WEIGHTS, values, strict=True))
    paired = risk.unflatten(0, (2, count))
    left, right = (practical.scale * canonical).unflatten(0, (2, count))
    consistency = (power(left - right).mean(-1) / power(clean).mean(-1).clamp_min(1e-8)).mean()
    projected = action(target)
    noise_power = power(practical.received - projected).mean(-1)
    observed_power = power(practical.received).mean(-1).clamp_min(1e-8)
    projection = (noise_power / observed_power).mean()
    estimated = F.smooth_l1_loss(adjusted.sigma.log(), (.5 * noise_power.detach()).clamp_min(1e-8).log())
    noise_spectrum = F.smooth_l1_loss(log_precision, source_precision(practical.received, projected))
    hard = .5 * (paired.mean() + paired.amax(0).mean()) + CONSISTENCY_WEIGHT * consistency
    hard += PROJECTION_LOSS * projection + VARIANCE_LOSS * estimated + SOURCE_PRECISION_WEIGHT * noise_spectrum
    return clean_training_loss(model, obs, clean), hard


def practical_probe(model):
    prior = model.real_prior
    action = prior.adjustment
    heads = (*(stage.out.weight for stage in prior.stages), prior.precision.network[-1].weight,
             action.local.weight, action.global_parameters.weight)
    return heads if action.coarse is None else (*heads, action.coarse[-1].weight)


def prior_parameter_groups(model):
    return [*spectral_groups(model),
            dict(params=list(model.real_prior.adjustment.parameters()), lr=ACTION_LR)]
