"""Recover the remaining receive-domain edit from intermediate LoRa waveforms."""

import math

import torch
from torch import nn

from experiments.pamf_restoration.models import complex_iq, pair

from .w24_multiscale_phase import PhaseField
from .w24_observation_residual import CHIRP_POINTS, nominal_chirp, offband_power
from .w24_received_unroll import constrain_received_edit


CONTINUATION_STEPS = 4


def replay_state(anchor, inferred, wanted, step):
    """Mix a known simulator path with the model's current endpoint."""
    progress = step / CONTINUATION_STEPS
    return torch.lerp(anchor, torch.lerp(inferred, wanted, .5), progress), progress


class ReceivedContinuation(nn.Module):
    """Predict an endpoint from the current IQ and the original noise witness."""

    constrain = staticmethod(constrain_received_edit)

    def __init__(self):
        super().__init__()
        self.temporal = PhaseField(9, 2)
        self.spectral = PhaseField(9, 2, circular=True)
        self.register_buffer('chirp', nominal_chirp(), persistent=False)
        self.register_buffer('bins', torch.arange(CHIRP_POINTS), persistent=False)

    def context(self, observed, anchor):
        base = anchor.unflatten(-1, (-1, CHIRP_POINTS))
        amplitude = base.abs()
        axis = torch.where(amplitude > 1e-8, base / amplitude.clamp_min(1e-8), 1.)
        sigma = (offband_power(observed) / math.log(2)).clamp_min(1e-5).sqrt()[:, None, None]
        carrier = torch.fft.fft(base * self.chirp.conj(), norm='ortho')
        peak = carrier.abs().argmax(-1, keepdim=True)
        gain = carrier.gather(-1, peak)
        frame = torch.where(gain.abs() > 1e-8, gain / gain.abs().clamp_min(1e-8), 1.)
        return axis, amplitude, sigma, peak, frame

    def endpoint(self, current, anchor, removed, context, progress):
        axis, amplitude, sigma, peak, frame = context
        elapsed = torch.full_like(amplitude, progress)
        level = sigma.log().expand_as(amplitude)
        accumulated = current - anchor
        coordinates = [value.reshape_as(axis) / sigma for value in (current, removed - accumulated, accumulated)]

        def channels(values):
            return tuple(pair(value.flatten(0, 1)).asinh() for value in values)

        temporal = channels(value * axis.conj() for value in coordinates)
        features = torch.stack((level, elapsed, (amplitude / sigma).log1p()), dim=-2).flatten(0, 1)
        native = complex_iq(self.temporal(torch.cat((*temporal, features), dim=1)).tanh()).reshape_as(axis)

        order = (self.bins + peak) % CHIRP_POINTS
        spectra = [torch.fft.fft(value * self.chirp.conj(), norm='ortho').gather(-1, order) * frame.conj()
                   for value in coordinates]
        carrier_level = spectra[0][..., :1].abs().log1p().expand_as(amplitude)
        band_features = torch.stack((level, elapsed, carrier_level), dim=-2).flatten(0, 1)
        aligned = complex_iq(self.spectral(torch.cat((*channels(spectra), band_features), dim=1)).tanh())
        spectrum = (aligned.reshape_as(axis) * frame).gather(-1, (self.bins - peak) % CHIRP_POINTS)
        band = torch.fft.ifft(spectrum, norm='ortho') * self.chirp
        proposal = accumulated + ((native * axis + band) * sigma).flatten(-2)
        return anchor + self.constrain(proposal, anchor, removed)

    def forward(self, observed, anchor, removed):
        context = self.context(observed, anchor)
        direct = self.endpoint(anchor, anchor, removed, context, 0.)
        current = torch.lerp(anchor, direct, 1 / CONTINUATION_STEPS)
        for stage in range(1, CONTINUATION_STEPS):
            goal = self.endpoint(current, anchor, removed, context, stage / CONTINUATION_STEPS)
            current = torch.lerp(current, goal, 1 / (CONTINUATION_STEPS - stage))
        return direct, current
