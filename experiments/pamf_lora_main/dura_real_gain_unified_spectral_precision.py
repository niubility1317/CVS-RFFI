"""Couple native real gain to the spectral precision of the unfolded prior."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_action_restore.operators import real_dot
from experiments.pamf_restoration.models import complex_iq, pair, zero_output


def rms(signal):
    return signal.abs().square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()


def spectral_increment(value, multiplier_delta):
    return torch.fft.ifft(multiplier_delta * torch.fft.fft(value))


def spectral_weighted_map(action, observed, proposal, weight, precision_delta, initial):
    """Two CG updates with an unchanged likelihood and a positive spectral prior."""
    def prior(value):
        return (value + spectral_increment(value, precision_delta)) / (SCALE**2)

    rhs = action.adjoint(weight * (observed - action(proposal)))
    delta = initial - proposal
    residual = rhs - action.adjoint(weight * action(delta)) - prior(delta)
    direction = residual
    squared = real_dot(residual, residual)
    for _ in range(2):
        normal = action.adjoint(weight * action(direction)) + prior(direction)
        alpha = squared / real_dot(direction, normal).clamp_min(1e-20)
        delta = delta + alpha[:, None] * direction
        residual = residual - alpha[:, None] * normal
        following = real_dot(residual, residual)
        direction = residual + (following / squared.clamp_min(1e-20))[:, None] * direction
        squared = following
    return proposal + delta


class SpectralPrecision(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Conv1d(4, 24, 5, padding=2, padding_mode='circular'),
                                     nn.SiLU(), zero_output(nn.Conv1d(24, 2, 1)))

    def forward(self, observed, local, innovation):
        spectrum = torch.fft.fft(torch.stack((observed, local, innovation), dim=1), norm='ortho')
        power = F.adaptive_avg_pool1d(spectrum.abs().square(), 32)
        relative = (power / power.mean(-1, keepdim=True).clamp_min(1e-12)).log1p()
        cross = (spectrum[:, 1:2].conj() * spectrum[:, 2:3]).real
        normalizer = (power[:, 1:2] * power[:, 2:3]).clamp_min(1e-24).sqrt()
        coherence = (F.adaptive_avg_pool1d(cross, 32) / normalizer).clamp(-1, 1)
        bands = self.network(torch.cat((relative, coherence), dim=1))
        logits = F.interpolate(bands, size=observed.shape[-1], mode='linear', align_corners=False)
        gain, precision = logits.tanh().unbind(1)
        return .10 * gain, torch.expm1(math.log(2.) * precision)


class SpectralPriorFusion(nn.Module):
    """The same two native branches and hard rule with frequency-dependent prior precision."""
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.head = SpectralPrecision()

    def branches(self, raw):
        local, quality = self.original.packet(raw)
        physical = self.original.physical
        scale = rms(raw).pow(physical.scale_exponent)
        observed = raw / scale
        received = pair(observed)
        coarse = physical.coarse(received)
        action, sigma = physical.estimator(received, coarse, variance_from_minimum=physical.variance_from_minimum)
        variance = sigma[:, None].expand_as(observed.real)
        weight = variance.reciprocal()
        logvar = variance.log().clamp(-16, 4)[:, None] / 8
        normalized = local / scale
        mismatch = action.adjoint(observed - action(normalized))
        gain, precision = self.head(observed, normalized, mismatch)
        local = local + spectral_increment(local, gain)
        current = complex_iq(coarse)
        for prior in physical.priors:
            innovation = pair(action.adjoint(observed - action(current)))
            innovation = innovation / (innovation.square().mean((1, 2), keepdim=True) + 1e-6).sqrt()
            proposal = coarse + SCALE * prior(torch.cat((received, coarse, pair(current), innovation, logvar), 1))
            current = spectral_weighted_map(action, observed, complex_iq(proposal), weight, precision, current)
        return local, scale * current, quality, sigma

    def forward(self, received, *, return_parts=False, routing='raw_protection'):
        paired = received.ndim == 3
        if paired:
            if received.shape[1:] != (2, 256) or received.dtype != torch.float32:
                raise ValueError('Expected native float32 WiSig I/Q [B,2,256]')
            received = complex_iq(received)
        if (received.ndim != 2 or received.shape[-1] not in (256, 8192)
                or received.dtype != torch.complex64 or not len(received)):
            raise ValueError('Expected the registered native complex64 sample grid')
        if routing != 'raw_protection':
            raise ValueError('Expected the registered hard routing rule')

        local, posterior, quality, variance = self.branches(received)
        scale = rms(received)
        normalized = received / scale
        delta = (local - received) / scale
        innovation = (posterior - received) / scale
        correlations = tuple((normalized[:, lag:] * normalized[:, :-lag].conj()).mean(1).abs()
                             for lag in (1, 4, 16))
        edits = tuple(rms(edit).log1p().squeeze(1) for edit in (delta, innovation, delta - innovation))
        alignment = tuple((edit * normalized.conj()).mean(1).real for edit in (delta, innovation))
        features = torch.stack((scale.squeeze(1).log(), variance.log(), quality.mean(1), quality.amin(1),
                                *correlations, *edits, *alignment), dim=1)
        weights = self.original.gate(features.clamp(-20, 20))
        recovery = torch.where(weights[:, 1:2] >= weights[:, 2:3], local, posterior)
        restored = torch.where(weights[:, :1] >= .90, received, recovery)
        outputs = restored, local, posterior
        if paired:
            outputs = tuple(pair(value) for value in outputs)
        return (*outputs, weights) if return_parts else outputs[0]
