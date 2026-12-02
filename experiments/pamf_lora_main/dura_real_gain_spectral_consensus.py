"""Fuse the real magnitudes and coherent phases of frozen native proposals."""

import torch
from torch import nn


BRANCHES = 3
FEATURES = 13


def spectrum(raw, proposals, projection_error, trust):
    """Return input-only features and a common packet phase coordinate."""
    if raw.ndim != 2 or proposals.shape != (len(raw), BRANCHES, raw.shape[-1]):
        raise ValueError('Three native proposals must match the received batch and width')
    if raw.dtype != torch.complex64 or proposals.dtype != raw.dtype:
        raise ValueError('Expected native complex64 IQ')
    scale = raw.abs().square().mean(-1, keepdim=True).clamp_min(1e-8)
    reference = proposals[:, :1]
    agreement = (proposals * reference.conj()).mean(-1)
    rotation = agreement.abs()
    unit = torch.where(rotation > 1e-8, agreement.conj() / rotation.clamp_min(1e-8),
                       torch.ones_like(agreement))
    aligned = proposals * unit.unsqueeze(-1)
    edit = (aligned - raw[:, None]).abs().square().mean(-1) / scale
    power = aligned.abs().square().mean(-1)
    ref_power = power[:, :1]
    coherence = agreement.abs() / (power * ref_power).clamp_min(1e-12).sqrt()
    gap = (aligned[:, 1] - aligned[:, 2]).abs().square().mean(-1, keepdim=True) / scale
    features = torch.cat((edit.log1p(), (power / scale).log1p(), coherence[:, 1:],
                          projection_error.log1p(), gap.log1p(), trust), dim=-1)
    return features, torch.fft.fft(aligned, norm='ortho')


class SpectralConsensus(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('center', torch.zeros(FEATURES))
        self.register_buffer('scale', torch.ones(FEATURES))
        self.weight = nn.Sequential(nn.Linear(FEATURES, 32), nn.SiLU(),
                                    nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, BRANCHES))
        nn.init.zeros_(self.weight[-1].weight)
        nn.init.zeros_(self.weight[-1].bias)

    @torch.no_grad()
    def calibrate(self, features):
        values = features.reshape(-1, FEATURES)
        self.center.copy_(values.mean(0))
        self.scale.copy_(values.std(0, unbiased=False).clamp_min(.02))

    def forward(self, features, branches):
        weights = self.weight(((features - self.center) / self.scale).clamp(-8., 8.)).softmax(-1)
        weights = weights.unsqueeze(-1)
        vector = (weights * branches).sum(-2)
        magnitude = (weights * branches.abs()).sum(-2)
        norm = vector.abs()
        reference = branches[..., 0, :]
        phase = torch.where(reference.abs() > 1.e-8, reference / reference.abs().clamp_min(1.e-8),
                            torch.ones_like(reference))
        phase = torch.where(norm > 1e-8, vector / norm.clamp_min(1e-8), phase)
        return torch.fft.ifft(magnitude * phase, norm='ortho')


def protect(waveform, clean_branch, trust, limit):
    """Retain the whole frozen clean waveform at the source-calibrated guard."""
    return torch.where(trust <= limit, clean_branch, waveform)
