"""Noise-invariant packet features for source-only restoration training."""

import torch
from torch import nn
from torch.nn import functional as F


SIGNATURE_STEPS = 1536
SIGNATURE_BATCH = 24
SIGNATURE_LAGS = (1, 4, 16)


class SourceSignature(nn.Module):
    """Encode relative phase and amplitude from deterministic W24 IQ."""

    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(
            nn.Conv1d(7, 32, 7, stride=2, padding=3), nn.SiLU(),
            nn.Conv1d(32, 48, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv1d(48, 48, 5, stride=2, padding=2), nn.SiLU(),
            nn.AdaptiveAvgPool1d(12),
        )
        self.embedding = nn.Sequential(nn.Linear(1152, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, 64))

    def features(self, iq):
        amplitude = iq.abs()
        scale = amplitude.square().mean(-1, keepdim=True).clamp_min(1e-10).sqrt()
        unit = iq / scale
        amplitude = unit.abs()
        phase = unit / amplitude.clamp_min(.05)
        features = [amplitude.log1p()]
        for lag in SIGNATURE_LAGS:
            increments = phase[..., lag:] * phase[..., :-lag].conj()
            carrier = increments.mean(-1, keepdim=True)
            carrier_phase = carrier / carrier.abs().clamp_min(.05)
            detail = increments * carrier_phase.conj()
            features.extend(F.pad(term, (0, lag)) for term in (detail.real, detail.imag))
        return torch.stack(features, dim=-2)

    def forward(self, iq):
        features = self.features(iq)
        responses = self.context(features.flatten(0, 1)).flatten(1).unflatten(0, iq.shape[:2])
        mean = responses.mean(1)
        deviation = (responses.var(1, unbiased=False) + 1e-5).sqrt()
        return F.normalize(self.embedding(torch.cat((mean, deviation), dim=-1)), dim=-1)


def pair_loss(first, second):
    """Match the same physical packet within an unlabeled source batch."""
    logits = first @ second.T / .12
    expected = torch.arange(logits.shape[0], device=logits.device)
    return .5 * (F.cross_entropy(logits, expected) + F.cross_entropy(logits.T, expected))


def signature_alignment(encoder, estimate, oracle):
    with torch.no_grad():
        target = encoder(oracle)
    restored = encoder(estimate)
    error = 1 - (restored * target).sum(-1)
    return .65 * error.mean() + .35 * pair_loss(restored, target)


def signature_geometry(encoder, estimate, oracle):
    """Distill the teacher's similarities, including non-matching packets."""
    with torch.no_grad():
        target = encoder(oracle)
        expected = (target @ target.T / .12).softmax(-1)
    restored = encoder(estimate)
    observed = restored @ target.T / .12
    relative = .5 * (F.kl_div(observed.log_softmax(-1), expected, reduction='batchmean')
                     + F.kl_div(observed.T.log_softmax(-1), expected, reduction='batchmean'))
    pointwise = .5 * (restored - target).square().sum(-1).mean()
    return .65 * pointwise + .35 * relative
