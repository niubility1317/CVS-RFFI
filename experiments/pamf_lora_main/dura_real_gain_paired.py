"""Real frequency gains applied to an independently trained physical correction."""

import torch
from torch import nn
from torch.nn import functional as F


class PhysicalResidualGain(nn.Module):
    """Initialize to the frozen anchor, with learnable signed real residual gains."""

    def __init__(self):
        super().__init__()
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
        wave = anchor + torch.fft.ifft(torch.fft.ifftshift(spectra[:, 2]*gain, dim=-1), norm='ortho')
        strength = gain.abs().amax(-1)*2
        return wave, torch.where((wave != anchor).any(-1), strength, 0.)


def paired_objective(clean, fused, physical, ground_fused, ground_physical, ground_anchor):
    """Fit impaired views to actual paired clean without any distorted-view teacher."""

    power = clean.abs().square().mean(-1).clamp_min(1e-8)

    def nmse(prediction, target):
        return ((prediction-target).abs().square().mean(-1)/power).mean()

    return (nmse(fused, clean) + .6*nmse(physical, clean) +
            2.*nmse(ground_fused, ground_anchor) + .4*nmse(ground_physical, clean))
