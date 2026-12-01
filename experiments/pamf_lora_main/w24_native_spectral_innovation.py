"""Observation-constrained frequency update for a coarse native-IQ estimate."""

import torch
from torch import nn


class SpectralInnovation(nn.Module):
    """Share frequency-power evidence across chirps while retaining individual phase."""

    def __init__(self, *, phase_aware=False, quadrature=False):
        super().__init__()
        if quadrature and not phase_aware:
            raise ValueError('Quadrature gain requires phase observations')
        self.phase_aware = phase_aware
        self.quadrature = quadrature
        self.gain = nn.Sequential(
            nn.Conv1d(8 if phase_aware else 6, 32, 7, padding=3, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(32, 32, 9, dilation=3, padding=12, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(32, 2 if quadrature else 1, 5, padding=2, padding_mode='circular'),
        )
        nn.init.zeros_(self.gain[-1].weight)
        nn.init.zeros_(self.gain[-1].bias)
        bins = torch.fft.fftfreq(1024).abs()
        self.register_buffer('noise_band', bins >= 1/3, persistent=False)
        self.register_buffer('edit_band', bins > 0, persistent=False)

    def coefficients(self, observed, coarse, *, static_band=False):
        width = observed.shape[-1]
        noise_band, edit_band = self.noise_band, self.edit_band
        if width != len(noise_band):
            bins = torch.fft.fftfreq(width, device=observed.device).abs()
            noise_band, edit_band = bins >= 1/3, bins > 0
        if static_band:
            noise_band = slice((width + 2) // 3, 2 * width // 3 + 1)
        y = torch.fft.fft(observed, norm='ortho')
        x = torch.fft.fft(coarse, norm='ortho')
        innovation = y - x
        observed_power = y.abs().square()
        outside = observed_power[..., noise_band].median(-1, keepdim=True).values
        noise = (outside / .69314718).clamp_min(1e-5)
        local = observed_power / noise
        estimate = x.abs().square() / noise
        residual = innovation.abs().square() / noise
        shared = tuple(power.mean(1, keepdim=True).expand_as(power) for power in (local, estimate, residual))
        features = torch.stack((local, estimate, residual, *shared), dim=-2).log1p()
        if self.phase_aware:
            relative = (x * y.conj() / noise) / ((1. + local) * (1. + estimate)).sqrt()
            phase = torch.stack((relative.real, relative.imag), dim=-2)
            features = torch.cat((features,phase),dim=-2)
        logits = self.gain(features.flatten(0, 1)).unflatten(0, features.shape[:2])
        real = logits[..., 0, :]
        if self.phase_aware:
            gain = torch.complex(real, logits[..., 1, :]) if self.quadrature else real
            gain = gain / (1. + gain.abs().square()).sqrt()
        else:
            gain = real.tanh()
        return y, x, innovation, gain, edit_band

    def forward(self, observed, coarse, *, static_band=False):
        _, _, innovation, gain, band = self.coefficients(observed, coarse, static_band=static_band)
        return torch.fft.ifft(.5 * gain * band * innovation, norm='ortho')
