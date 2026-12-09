"""Learn signed responses to source-side analog IQ interventions."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .w24_observation_residual import CHIRP_POINTS, nominal_chirp


FAMILIES = ('cubic_amplitude', 'cubic_phase', 'image_real', 'image_imag', 'memory_real', 'memory_imag')
STRENGTH = .055


def intervention(wave, coefficients):
    """Inject calibrated cubic, image and delayed-nonlinearity components."""
    packet = wave.reshape(-1, CHIRP_POINTS)
    power = np.square(np.abs(packet), dtype=np.float64)
    energy = power.sum(-1, keepdims=True)
    total = np.maximum(energy.sum(), 1e-20)
    amplitude = np.minimum(power / (total / packet.size), 9.)
    cubic = packet * amplitude
    # The delay is continuous over the full waveform with a zero leading context.
    memory = np.concatenate((np.zeros(1, dtype=cubic.dtype), cubic.ravel()[:-1])).reshape(packet.shape)
    perturbation = np.zeros_like(packet, dtype=np.complex128)
    for atom, (real, imag) in zip((cubic, packet.conj(), memory), coefficients.reshape(3, 2), strict=True):
        projection = (packet.conj() * atom).sum(-1, keepdims=True) / np.maximum(energy, 1e-20)
        transverse = atom - projection * packet
        norm = max(float(np.linalg.norm(transverse)), 1e-10)
        perturbation += (real + 1j * imag) * transverse / norm
    return (STRENGTH * np.sqrt(total / 3.) * perturbation).astype(np.complex64).ravel()


class InterventionEncoder(nn.Module):
    """A source packet representation with six signed intervention coordinates."""

    def __init__(self):
        super().__init__()
        self.register_buffer('chirp', nominal_chirp(), persistent=False)
        self.context = nn.Sequential(
            nn.Conv1d(4, 24, 9, stride=2, padding=4), nn.SiLU(),
            nn.Conv1d(24, 32, 7, stride=2, padding=3), nn.SiLU(),
            nn.Conv1d(32, 40, 5, stride=2, padding=2), nn.SiLU(),
            nn.AdaptiveAvgPool1d(8),
        )
        self.readout = nn.Sequential(nn.Linear(640, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, len(FAMILIES)))

    def forward(self, wave):
        rms = wave.abs().square().mean(-1, keepdim=True).clamp_min(1e-10).sqrt()
        chirps = (wave / rms).unflatten(-1, (-1, CHIRP_POINTS))
        direct, image = chirps * self.chirp.conj(), chirps * self.chirp
        fields = torch.stack((direct.real, direct.imag, image.real, image.imag), dim=2).asinh()
        responses = self.context(fields.flatten(0, 1)).flatten(1).unflatten(0, chirps.shape[:2])
        mean = responses.mean(1)
        spread = (responses.var(1, unbiased=False) + 1e-7).sqrt()
        return 8. * self.readout(torch.cat((mean, spread), dim=1))


def observed_response(encoder, pairs):
    """Return counterfactual minus factual coordinates for exact and two noisy pairs."""
    encoded = encoder(pairs.flatten(0, 2)).unflatten(0, pairs.shape[:3])
    return encoded[:, :, 1] - encoded[:, :, 0]


def intervention_loss(response, coefficients):
    expected = coefficients[:, None].expand_as(response)
    error = F.smooth_l1_loss(response, expected, beta=.25, reduction='none').mean(dim=(0, 2))
    return .5 * error[0] + .25 * (error[1] + error[2])
