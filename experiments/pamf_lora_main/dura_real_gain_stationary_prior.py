"""Fit the means of the R17 priors from the source-only MAP stationary equation."""

import torch

from experiments.pamf_action_restore.models import SCALE


PRIOR_LOSS_WEIGHT = .50
CLEAN_PRIOR_WEIGHT = .15
SOURCE_COMPENSATION_LIMIT = .22
STAGE_WEIGHTS = (.15, .30, .55)


@torch.no_grad()
def source_prior_target(clean, observed, action, sigma):
    """Compute the MAP prior center for which clean solves the normal equation."""
    return prior_target_from_residual(clean, action, action(clean) - observed, sigma)


@torch.no_grad()
def prior_target_from_residual(clean, action, residual, sigma):
    compensation = action.adjoint(residual) * (SCALE**2 / sigma[..., None])
    limit = SOURCE_COMPENSATION_LIMIT * clean.norm(dim=-1, keepdim=True)
    budget = (limit / compensation.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp_max(1.)
    return clean + budget * compensation


def proposal_loss(proposals, target, source_clean, batch):
    # Window power comes from the source clean waveform, before compensating for noise.
    scale = source_clean.abs().square().mean(-1).clamp_min(1e-8)
    error = (proposals - target).abs().square().mean(-1) / scale
    first, second, unaltered = error.unflatten(-1, (3, batch)).unbind(1)
    practical = .25 * (first + second) + .50 * torch.maximum(first, second)
    stage_risk = practical.mean(-1) + CLEAN_PRIOR_WEIGHT * unaltered.mean(-1)
    return PRIOR_LOSS_WEIGHT * (stage_risk * stage_risk.new_tensor(STAGE_WEIGHTS)).sum()


def source_proposal_loss(proposals, source_clean, observed, action, sigma, batch):
    target = source_prior_target(source_clean, observed, action, sigma)
    # For the unaltered view directly preserve the real source-clean coordinates.
    target = torch.cat((target[:2 * batch], source_clean[2 * batch:]))
    return proposal_loss(proposals, target, source_clean, batch)


def training_endpoints(model, teacher, left, right, clean):
    batch = len(clean)
    restored, trace = model.recover(torch.cat((left, right, clean)), trace=True)
    wave = restored[0]
    proposals, scale, observed, action, sigma, _, _ = trace
    source_clean = clean.repeat(3, 1) / scale
    loss = source_proposal_loss(proposals, source_clean, observed, action, sigma, batch)
    return wave.reshape(3, 1, batch, -1), teacher(wave).reshape(3, 1, batch, -1), loss
