"""Confidence-gated pseudo-label loss for authorized source-U teachers."""
import torch
import torch.nn.functional as F


def source_pseudo_ce(clean_logits, restored_logits, threshold=.95):
    clean_probability = clean_logits.detach().softmax(-1)
    confidence, labels = clean_probability.max(-1)
    accepted = confidence >= threshold
    losses = F.cross_entropy(restored_logits, labels, reduction='none')
    return (losses * accepted).sum() / accepted.sum().clamp_min(1), accepted
