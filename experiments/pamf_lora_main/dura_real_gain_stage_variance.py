"""Calibrate each R17 solve with the current packet innovation and R07 variance."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_lora_main.dura_real_gain_stage_trust import TrustedStageRecovery, energy
from experiments.pamf_lora_main.dura_real_gain_stationary_prior import prior_target_from_residual, proposal_loss
from experiments.pamf_restoration.models import zero_output


VARIANCE_FACTOR = 4.
LOG_LIMIT = math.log(VARIANCE_FACTOR)
VARIANCE_LOSS_WEIGHT = .20
CLEAN_LOSS_WEIGHT = .25


class CalibratedStageRecovery(TrustedStageRecovery):
    def __init__(self, original, anchor):
        super().__init__(original, anchor)
        self.noise_calibration = nn.Sequential(
            nn.Linear(7, 32), nn.SiLU(), zero_output(nn.Linear(32, 1)))

    def solver_variance(self, observed, current, local, residual, adjoint, sigma, fraction, trust, *, reference=None):
        received_power = energy(observed)
        residual_power = energy(residual)
        adjoint_power = energy(adjoint)
        similarity = (current.conj() * adjoint).mean(-1).real
        similarity = similarity / (energy(current) * adjoint_power).sqrt()
        strength = trust[:, 0, 0].clamp(0., 1.)
        features = torch.stack((
            (sigma / received_power).log(),
            (residual_power / (2. * sigma)).log(),
            (adjoint_power / residual_power).log(),
            (energy(local - current) / received_power).log(),
            similarity.clamp(-1., 1.),
            strength,
            torch.full_like(sigma, fraction),
        ), dim=-1).clamp(-12., 12.)
        relative_log_variance = LOG_LIMIT * self.noise_calibration(features).squeeze(-1).tanh() * strength
        return sigma * relative_log_variance.exp()


@torch.no_grad()
def source_variance_target(residual, baseline_sigma, batch):
    real_variance = .5 * energy(residual)
    desired = (real_variance / baseline_sigma).log().clamp(-LOG_LIMIT, LOG_LIMIT)
    return torch.cat((desired[:2 * batch], torch.zeros_like(desired[2 * batch:])))


def calibration_loss(effective_sigma, baseline_sigma, reference, batch):
    relative = (effective_sigma / baseline_sigma).log()
    error = F.smooth_l1_loss(relative, reference.expand_as(relative), reduction='none', beta=.50)
    left, right, clean = error.unflatten(-1, (3, batch)).unbind(1)
    practical = .25 * (left + right) + .50 * torch.maximum(left, right)
    return VARIANCE_LOSS_WEIGHT * (practical.mean() + CLEAN_LOSS_WEIGHT * clean.mean())


def training_endpoints(model, teacher, left, right, clean):
    batch = len(clean)
    restored, trace = model.recover(torch.cat((left, right, clean)), trace=True)
    proposals, scale, observed, action, baseline, calibrated, _, _, _ = trace
    source_clean = clean.repeat(3, 1) / scale
    residual = action(source_clean) - observed
    target = prior_target_from_residual(source_clean, action, residual, calibrated)
    unaltered = source_clean[2 * batch:].expand(len(proposals), -1, -1)
    target = torch.cat((target[:, :2 * batch], unaltered), dim=1)
    noise_target = source_variance_target(residual, baseline, batch)
    loss = proposal_loss(proposals, target, source_clean, batch) + calibration_loss(calibrated, baseline, noise_target, batch)
    wave = restored[0]
    return wave.reshape(3, 1, batch, -1), teacher(wave).reshape(3, 1, batch, -1), loss
