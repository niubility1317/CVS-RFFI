"""Confidence-gated pseudo-label loss for authorized source-U teachers."""
import torch
import torch.nn.functional as F


def source_pseudo_ce(clean_logits, restored_logits, threshold=.95, wrong_weight=1.):
    clean_probability = clean_logits.detach().softmax(-1)
    confidence, labels = clean_probability.max(-1)
    accepted = confidence >= threshold
    losses = F.cross_entropy(restored_logits, labels, reduction='none')
    wrong = restored_logits.detach().argmax(-1) != labels
    weights = torch.where(wrong, wrong_weight, 1.)
    return (losses * accepted * weights).sum() / accepted.sum().clamp_min(1), accepted


def joint_expert_failure_ce(clean_logits, first_logits, second_logits, restored_logits, threshold=.95):
    if (clean_logits.ndim != 2 or any(x.shape != clean_logits.shape for x in (first_logits, second_logits, restored_logits))
            or any(not torch.isfinite(x).all() for x in (clean_logits, first_logits, second_logits, restored_logits))):
        raise ValueError('Matching finite source teacher logits required')
    probability = clean_logits.detach().softmax(-1)
    confidence, labels = probability.max(-1)
    hard = ((confidence >= threshold) & (first_logits.detach().argmax(-1) != labels)
            & (second_logits.detach().argmax(-1) != labels))
    losses = F.cross_entropy(restored_logits, labels, reduction='none')
    return (losses * hard).sum() / hard.sum().clamp_min(1), hard
