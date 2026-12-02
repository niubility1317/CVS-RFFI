"""Redistribute R17's observation precision using two received-domain residuals."""

import torch
from torch.nn import functional as F

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main.dura_real_gain_stage_trust import TrustedStageRecovery
from experiments.pamf_lora_main.dura_real_gain_stationary_prior import bounded_prior_target, proposal_loss


POWER_SMOOTHING = 5
MIN_PRECISION_SCALE = .25


def robust_variance(residual, reference_power, sigma, trust):
    # Keep a sample influential if either candidate explains it in the received domain.
    unexplained = torch.minimum(residual.abs().square(), reference_power)
    smoothed = F.avg_pool1d(unexplained[:, None], POWER_SMOOTHING, stride=1,
                            padding=POWER_SMOOTHING // 2, count_include_pad=False).squeeze(1)
    sigma = sigma[:, None]
    robust_precision = (1. + smoothed / (2. * sigma)).rsqrt().clamp_min(MIN_PRECISION_SCALE)
    profile = robust_precision / robust_precision.mean(-1, keepdim=True)
    relative_precision = torch.lerp(torch.ones_like(profile), profile, trust[:, 0].clamp(0., 1.))
    return sigma / relative_precision


class RobustLikelihoodRecovery(TrustedStageRecovery):
    def likelihood_reference(self, observed, local, action):
        return (observed - action(local)).abs().square()

    def solver_variance(self, observed, current, local, residual, adjoint, sigma, fraction, trust, *, reference=None):
        return robust_variance(residual, reference, sigma, trust)


def without_robust_likelihood(model, observed):
    return model.recover(observed, enable_adaptive_likelihood=False)[0]


@torch.no_grad()
def source_weighted_target(clean, residual, action, stage_variance):
    # With spatially varying variance, weight the residual before applying the adjoint.
    compensation = torch.stack([action.adjoint(residual / variance) for variance in stage_variance]) * (SCALE**2)
    return bounded_prior_target(clean, compensation)


def training_endpoints(model, teacher, left, right, clean):
    batch = len(clean)
    restored, trace = model.recover(torch.cat((left, right, clean)), trace=True)
    proposals, scale, observed, action, _, variance, _, _, _ = trace
    source_clean = clean.repeat(3, 1) / scale
    target = source_weighted_target(source_clean, action(source_clean) - observed, action, variance)
    unaltered = source_clean[2 * batch:].expand(len(proposals), -1, -1)
    target = torch.cat((target[:, :2 * batch], unaltered), dim=1)
    loss = proposal_loss(proposals, target, source_clean, batch)
    wave = restored[0]
    return wave.reshape(3, 1, batch, -1), teacher(wave).reshape(3, 1, batch, -1), loss
