"""Balance source-only repair and preservation in matched native training pairs."""

import numpy as np
import torch
from torch.nn import functional as F

from experiments.pamf_lora_main.unified_teacher_gradient_probe import smooth_margin


LOW_URBAN_SLOT = 5
PARTNER = (5, 5, 5, 5, 5, 3)


def low_urban_mask(n, device):
    first = torch.arange(n, device=device) % len(PARTNER) == LOW_URBAN_SLOT
    return torch.stack((first, ~first))


def failure_sampler(failed):
    # Populate both groups without repeating any physical packet in a batch.
    hard = np.flatnonzero(failed)
    ordinary = np.flatnonzero(~failed)

    def draw(rng, batch):
        if batch > len(failed):
            raise ValueError('Batch exceeds the registered source pool')
        count_hard = min(len(hard), max(batch // 2, batch - len(ordinary)))
        a = rng.choice(hard, count_hard, replace=False)
        b = rng.choice(ordinary, batch - count_hard, replace=False)
        return rng.permutation(np.concatenate((a, b)))

    return draw


def recognition_loss(scores, fixed, label, confidence, low_urban):
    failed = fixed.argmax(-1) != label[None]
    repeated = label.expand_as(failed).reshape(-1)
    margin = smooth_margin(scores.flatten(0, 1), repeated).reshape_as(failed)
    fixed_margin = smooth_margin(fixed.flatten(0, 1), repeated).reshape_as(failed)
    weight = (.25 + .75 * confidence[None]) * (1. + .5 * low_urban)
    repair_weight = weight * failed
    keep_weight = weight * ~failed
    repair = (repair_weight * F.softplus(.5 - margin)).sum() / repair_weight.sum().clamp_min(1.e-8)
    keep = (keep_weight * F.relu(fixed_margin - .25 - margin).square()).sum() / keep_weight.sum().clamp_min(1.e-8)
    return repair + keep
