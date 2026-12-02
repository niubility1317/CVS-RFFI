"""More legal source IQ for the same frozen-frontend DURA and real gain."""

import torch

from experiments.pamf_lora_main.dura_real_gain_stationary_prior import source_proposal_loss


SUPPLEMENT_BATCH = 12
SUPPLEMENT_WEIGHT = .25


def paired_iq_loss(model, clean, left, right):
    restored, trace = model.recover(torch.cat((left, right, clean)), trace=True)
    proposals, scale, observed, action, sigma, _, _, extra_prior, _ = trace
    source_clean = clean.repeat(3, 1)
    prior_loss = source_proposal_loss(proposals, source_clean / scale, observed, action, sigma, len(clean),
                                     extra_prior=extra_prior)
    error = (restored[0] - source_clean).abs().square().mean(1)
    power = source_clean.abs().square().mean(1).clamp_min(1e-8)
    practical_a, practical_b, intact = (error / power).unflatten(0, (3, -1)).unbind(0)
    practical = .25 * (practical_a + practical_b) + .50 * torch.maximum(practical_a, practical_b)
    return SUPPLEMENT_WEIGHT * (prior_loss + practical.mean() + .25 * intact.mean())
