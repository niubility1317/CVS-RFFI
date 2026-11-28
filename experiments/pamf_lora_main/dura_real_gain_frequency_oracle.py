"""Source-IQ-only per-frequency supervision for two fixed restorers."""

import torch
import torch.nn.functional as F


def frequency_oracle_loss(weight, clean, dura, r17):
    """Supervise a real DURA weight using source clean complex IQ only."""
    with torch.no_grad():
        target, a, b = (torch.fft.fft(z, norm='ortho') for z in (clean, dura, r17))
        ea, eb = (a-target).abs().square(), (b-target).abs().square()
        confidence = (ea-eb).abs() / (ea+eb+1e-8)
        label = (ea < eb).to(weight.dtype)
    return (confidence * F.binary_cross_entropy(weight, label, reduction='none')).mean()


def equalized_frequency_oracle_loss(weight, clean, dura, r17):
    """Give weaker source-clean frequency bins bounded relative importance."""
    with torch.no_grad():
        target, a, b = (torch.fft.fft(z, norm='ortho') for z in (clean, dura, r17))
        ea, eb = (a-target).abs().square(), (b-target).abs().square()
        confidence = (ea-eb).abs() / (ea+eb+1e-8)
        label = (ea < eb).to(weight.dtype)
        power = target.abs().square()
        relative = power / (power.mean(-1, keepdim=True) + 1e-8)
        importance = (1 / (0.1 + relative)).clamp(max=4.)
        importance = importance / importance.mean(-1, keepdim=True)
    return (importance * confidence * F.binary_cross_entropy(weight, label, reduction='none')).mean()
