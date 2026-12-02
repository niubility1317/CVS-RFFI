"""Preserve source clean class margins against competitors in the original R17."""

import torch
from torch.nn import functional as F

from experiments.pamf_lora_main import dura_real_gain_soft_identity_risk as source


ANCHOR_RIVAL_WEIGHT = .75
MAX_MARGIN = 1.5
MIN_MARGIN_FRACTION = .50
WORST_VIEW_WEIGHT = .50
CLEAN_WEIGHT = .50
LOSS_WEIGHT = .50


def class_gaps(logits):
    return logits.unsqueeze(-1) - logits.unsqueeze(-2)


@torch.no_grad()
def source_competition(clean, anchor):
    direction = class_gaps(clean)
    confidence = direction.clamp_min(0.).tanh()
    preferred = clean.softmax(-1)
    rival = ANCHOR_RIVAL_WEIGHT * anchor.softmax(-1) + (1. - ANCHOR_RIVAL_WEIGHT) * preferred
    weights = preferred.unsqueeze(-1) * rival.unsqueeze(-2) * confidence
    weights = weights / weights.sum((-2, -1), keepdim=True).clamp_min(1e-8)

    upper = direction.clamp(0., MAX_MARGIN)
    keep = torch.maximum(MIN_MARGIN_FRACTION * upper, class_gaps(anchor))
    margin = torch.minimum(upper, keep)
    return margin, weights


def deficit(logits, margin, weights):
    shortfall = (margin - class_gaps(logits)).clamp_min(0.)
    penalty = F.smooth_l1_loss(shortfall, torch.zeros_like(shortfall), reduction='none', beta=.25)
    return (penalty * weights).sum((-2, -1))


def rival_margin(scores, clean, anchor):
    margin, weights = source_competition(clean, anchor)
    losses = deficit(scores, margin, weights)
    original = deficit(anchor.detach(), margin, weights)
    practical = losses[:2].mean(0) + WORST_VIEW_WEIGHT * (losses[:2] - original[:2]).amax(0)
    return practical.mean() + CLEAN_WEIGHT * losses[2].mean()


def training_readout(teacher, clean, probe, proof, *, smoke):
    readout, compare = source.training_readout(teacher, clean, probe, proof, smoke=smoke)
    step = 0

    def objective(wave, scores, clean_logits, old_iq, old_scores, rows):
        nonlocal step
        previous = compare(wave, scores, clean_logits, old_iq, old_scores, rows)
        protection = rival_margin(scores[:, 0], clean_logits, old_scores[:, 0])
        step += 1
        if step == 1 or step % 200 == 0:
            print('SOURCE_RIVAL_MARGIN', step, float(protection.detach()), flush=True)
        if not smoke and step == proof['steps']:
            proof['final_source_rival_margin'] = float(protection.detach())
        return previous + LOSS_WEIGHT * protection

    return readout, objective
