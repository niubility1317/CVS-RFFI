"""Real frequency gains applied to an independently trained physical correction."""

import torch
from torch import nn
from torch.nn import functional as F


class PhysicalResidualGain(nn.Module):
    """Initialize to the frozen anchor, with learnable signed real residual gains."""

    def __init__(self, *, relative_limit=None):
        super().__init__()
        self.relative_limit = relative_limit
        self.network = nn.Sequential(nn.Conv1d(4, 24, 3, padding=1, padding_mode='circular'),
                                     nn.SiLU(), nn.Conv1d(24, 1, 3, padding=1, padding_mode='circular'))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, anchor, observed, physical):
        residual = physical-anchor
        spectra = torch.fft.fftshift(torch.fft.fft(torch.stack((anchor, observed, residual), dim=1),
                                                  dim=-1, norm='ortho'), dim=-1)
        power = spectra.abs().square()
        scale = power[:, 1].mean(-1, keepdim=True).clamp_min(1e-8)
        cross = (spectra[:, 2]*spectra[:, 0].conj()).real / (power[:, 0]+.002*scale)
        features = torch.cat(((power/scale[:, None]).log1p(), cross.tanh()[:, None]), dim=1)
        prior = self.network(F.adaptive_avg_pool1d(features, 24))
        gain = .5 * F.interpolate(prior, size=residual.shape[-1], mode='linear',
                                   align_corners=False).squeeze(1).tanh()
        correction = torch.fft.ifft(torch.fft.ifftshift(spectra[:, 2]*gain, dim=-1), norm='ortho')
        if self.relative_limit is not None:
            budget = self.relative_limit * torch.linalg.vector_norm(anchor, dim=-1, keepdim=True)
            norm = torch.linalg.vector_norm(correction, dim=-1, keepdim=True)
            correction = correction * (budget / norm.clamp_min(1e-12)).clamp(max=1.)
        wave = anchor + correction
        strength = gain.abs().amax(-1)*2
        return wave, torch.where((wave != anchor).any(-1), strength, 0.)


def paired_objective(clean, fused, physical, ground_fused, ground_physical, ground_anchor):
    """Fit impaired views to actual paired clean without any distorted-view teacher."""

    power = clean.abs().square().mean(-1).clamp_min(1e-8)

    def nmse(prediction, target):
        return ((prediction-target).abs().square().mean(-1)/power).mean()

    return (nmse(fused, clean) + .6*nmse(physical, clean) +
            2.*nmse(ground_fused, ground_anchor) + .4*nmse(ground_physical, clean))


def local_shape_loss(prediction, clean):
    """Compare eight intervals in a common packet phase frame."""
    prediction = prediction.unflatten(-1, (8, -1))
    clean = clean.unflatten(-1, (8, -1))
    cross = (prediction * clean.conj()).sum(-1)
    prediction_energy = prediction.abs().square().sum(-1)
    clean_energy = clean.abs().square().sum(-1)
    floor = (1e-6 * clean_energy.mean(-1, keepdim=True)).clamp_min(1e-12)
    common = cross.sum(-1, keepdim=True)
    phase = common / common.abs().clamp_min(floor)
    scale = ((prediction_energy + floor) * (clean_energy + floor)).sqrt()
    correlation = (cross * phase.conj()).real / scale
    active = clean_energy / (clean_energy + floor)
    return ((active * (1. - correlation)).sum(-1) / active.sum(-1).clamp_min(1.)).mean()


def local_shape_objective(clean, fused, physical, ground_fused, ground_physical, ground_anchor):
    hold = (ground_fused-ground_anchor).abs().square().sum(-1)
    hold = (hold / ground_anchor.abs().square().sum(-1).clamp_min(1e-8)).mean()
    return (local_shape_loss(fused, clean) + .6*local_shape_loss(physical, clean) +
            2.*hold + .4*local_shape_loss(ground_physical, clean))


def channel_reprojection_loss(projected, measured):
    """Robust, normalized error when the estimated channel acts on source IQ."""
    power = measured.abs().square().mean(-1, keepdim=True).clamp_min(1e-8)
    return ((projected - measured).abs().square() / power).log1p().mean()
