"""Estimate additive complex interference in DURA's observation coordinates."""

import torch
from torch import nn
from functools import partial

from experiments.pamf_restoration.models import complex_iq, pair

from .data import BANDWIDTH_HZ
from .w24_native_dura import capture_scale


class ObservationResidual(nn.Module):
    """Separate a pointwise noise estimate from the action and clean-IQ priors."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(4, 24, 9, padding=4),
            nn.SiLU(),
            nn.Conv1d(24, 24, 9, dilation=4, padding=16),
            nn.SiLU(),
            nn.Conv1d(24, 24, 9, dilation=16, padding=64),
            nn.SiLU(),
            nn.Conv1d(24, 2, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, observed, predicted_received):
        discrepancy = observed - predicted_received
        return complex_iq(self.network(torch.cat((pair(observed), pair(discrepancy)), dim=1)))


CHIRP_POINTS = 1024
NATIVE_FS = 1_000_000
OFFBAND_START = 180_000


class ChirpObservationResidual(ObservationResidual):
    """Apply the same complex residual network in each chirp's unwound frame."""

    def __init__(self):
        super().__init__()
        time = torch.arange(CHIRP_POINTS, dtype=torch.float64) / NATIVE_FS
        duration = CHIRP_POINTS / NATIVE_FS
        phase = 2 * torch.pi * BANDWIDTH_HZ * (time.square() / (2 * duration) - time / 2)
        self.register_buffer('chirp', torch.exp(1j * phase).to(torch.complex64), persistent=False)

    def forward(self, observed, predicted_received):
        observed, predicted = (x.reshape(-1, CHIRP_POINTS) * self.chirp.conj()
                               for x in (observed, predicted_received))
        estimate = super().forward(observed, predicted)
        return (estimate * self.chirp).reshape(-1, 8 * CHIRP_POINTS)


def offband_power(normalized):
    """Robust packet noise cue from outside the nominal 125 kHz chirp band."""
    frequency = torch.fft.fftfreq(normalized.shape[-1], d=1 / NATIVE_FS, device=normalized.device)
    spectrum = torch.fft.fft(normalized, norm='ortho')
    return spectrum[:, frequency.abs() >= OFFBAND_START].abs().square().median(dim=-1).values


def keep_low_noise(raw, candidate, active):
    return torch.where(active[:, None], candidate, raw)


def anchor_projection(measured, removed_noise, proposal):
    """Keep each chirp's complex gain and bound the remaining DURA edit."""
    anchor = measured.unflatten(-1, (-1, CHIRP_POINTS))
    removed = removed_noise.unflatten(-1, (-1, CHIRP_POINTS))
    delta = (proposal - measured).reshape_as(anchor)
    gain = (anchor.conj() * delta).sum(-1, keepdim=True)
    gain = gain / anchor.abs().square().sum(-1, keepdim=True).clamp_min(1e-12)
    transverse = delta - anchor * gain
    radius = .25 * torch.linalg.vector_norm(removed, dim=-1, keepdim=True)
    norm = torch.linalg.vector_norm(transverse, dim=-1, keepdim=True)
    return measured + (transverse * (radius / norm.clamp_min(1e-12)).clamp_max(1.)).flatten(-2)


def anchored_unroll(dura, received, coarse, action, variance, measurement, removed_noise):
    project = partial(anchor_projection, measurement, removed_noise)
    return complex_iq(dura.unroll(received, coarse, action, variance, measurement=measurement, project=project))


def observation_context(dura, raw):
    scale = capture_scale(raw)
    observed = raw / scale
    received = pair(observed)
    coarse, action, variance = dura.estimate(received)
    predicted_received = action(complex_iq(coarse))
    return scale, observed, received, coarse, action, variance, predicted_received


def restore_with_residual(dura, residual, raw):
    scale, observed, received, coarse, action, variance, predicted = observation_context(dura, raw)
    measured = observed - residual(observed, predicted)
    output = dura.unroll(received, coarse, action, variance, measurement=measured)
    return complex_iq(output) * scale
