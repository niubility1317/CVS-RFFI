"""Source-only margin protection for packets a frozen baseline gets right."""

import torch
from torch.nn import functional as F


def no_harm_loss(logits, baseline_logits, targets, active):
    target = targets[:, None]
    selected = logits.gather(1, target).squeeze(1)
    other = logits.scatter(1, target, float('-inf')).max(1).values
    eligible = active & baseline_logits.detach().argmax(1).eq(targets)
    weights = eligible.to(logits.dtype)
    return (F.relu(.5 - selected + other) * weights).sum() / weights.sum().clamp_min(1)
