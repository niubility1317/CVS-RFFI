"""A shared spectral preconditioner for DURA's two-step MAP solve."""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_action_restore.operators import real_dot


class SpectralPreconditioner(nn.Module):
    """Predict positive real FFT-bin weights solely from current-packet IQ."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(3, 12, kernel_size=3, padding=1, padding_mode='circular'),
            nn.SiLU(),
            nn.Conv1d(12, 1, kernel_size=3, padding=1, padding_mode='circular'),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, received, reference, adjoint_residual):
        values = torch.stack((received, reference, adjoint_residual), dim=1)
        spectra = torch.fft.fftshift(torch.fft.fft(values, dim=-1, norm='ortho'), dim=-1)
        power = spectra.real.square() + spectra.imag.square()
        scale = received.abs().square().mean(-1).clamp_min(1e-8)[:, None, None]
        features = F.adaptive_avg_pool1d((power / scale).log1p(), 16)
        estimate = F.interpolate(self.network(features), size=received.shape[-1],
                                 mode='linear', align_corners=False).squeeze(1)
        weights = 1. + .75 * estimate.tanh()
        return torch.fft.ifftshift(weights, dim=-1)


def _precondition(residual, weights):
    # Adding the deviation leaves unit weights exactly equal to the residual
    # in floating point, while still differentiating through the FFT weights.
    correction = torch.fft.ifft(torch.fft.fft(residual) * (weights - 1.))
    return residual + correction


def preconditioned_map(action, received, prior, variance, weights, *, steps=2, initial=None):
    """Solve the original MAP system using a fixed spectral preconditioner per call."""
    if variance.shape in ((len(received),), (len(received), 1)):
        variance = variance.reshape(-1, 1).expand_as(received.real)
    if (variance.shape != received.shape or variance.is_complex() or
            not (torch.isfinite(variance) & (variance > 0)).all() or steps < 1):
        raise ValueError('Positive finite current-window variance and step count required')
    if (weights.shape != received.shape or not weights.is_floating_point() or
            not (torch.isfinite(weights) & (weights > 0)).all()):
        raise ValueError('Positive finite real FFT weights matching the current window required')

    precision = variance.reciprocal()
    prior_variance = SCALE ** 2
    residual = action.adjoint(precision * (received - action(prior)))
    if initial is None:
        delta = torch.zeros_like(prior)
    else:
        if initial.shape != prior.shape or not initial.is_complex() or not torch.isfinite(initial).all():
            raise ValueError('Finite matched current-window warm start required')
        delta = initial - prior
        residual = residual - action.adjoint(precision * action(delta)) - delta / prior_variance

    direction = _precondition(residual, weights)
    residual_product = real_dot(residual, direction)
    for step in range(steps):
        normal = action.adjoint(precision * action(direction)) + direction / prior_variance
        alpha = residual_product / real_dot(direction, normal).clamp_min(1e-20)
        delta = delta + alpha[:, None] * direction
        if step + 1 == steps:
            break
        residual = residual - alpha[:, None] * normal
        preconditioned = _precondition(residual, weights)
        following = real_dot(residual, preconditioned)
        beta = following / residual_product.clamp_min(1e-20)
        direction = preconditioned + beta[:, None] * direction
        residual_product = following
    return prior + delta
