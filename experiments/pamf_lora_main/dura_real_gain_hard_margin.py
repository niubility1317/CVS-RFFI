"""Source-label margin loss weighted by a frozen reader's difficulty."""

import torch
from torch.nn import functional as F


def hard_margin_loss(logits, baseline_logits, targets, active):
    target = targets[:, None]
    selected = logits.gather(1, target).squeeze(1)
    base_selected = baseline_logits.gather(1, target).squeeze(1)
    masked = logits.scatter(1, target, float('-inf'))
    base_masked = baseline_logits.scatter(1, target, float('-inf'))
    margin = selected - masked.max(1).values
    baseline_margin = base_selected - base_masked.max(1).values
    weight = 1. + 3. * torch.sigmoid(-baseline_margin.detach())
    mask = active.to(logits.dtype)
    return (F.softplus(.5-margin) * weight * mask).sum() / mask.sum().clamp_min(1)
