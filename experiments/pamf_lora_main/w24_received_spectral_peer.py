"""Refine a received LoRa packet using matched spectral bins from its other chirps."""

import math

import torch
from torch import nn

from experiments.pamf_restoration.models import complex_iq, pair

from .w24_observation_residual import CHIRP_POINTS, nominal_chirp, offband_power
from .w24_received_unroll import constrain_received_edit


CHANNELS = 24
CHIRPS = 8


class SpectralPeerMix(nn.Module):
    """Use each chirp as a query and only the remaining chirps as values."""

    def __init__(self):
        super().__init__()
        self.normalize = nn.LayerNorm(CHANNELS)
        self.query_key = nn.Linear(CHANNELS, 2 * CHANNELS, bias=False)
        self.value = nn.Linear(CHANNELS, CHANNELS, bias=False)
        self.register_buffer('diagonal', torch.eye(CHIRPS, dtype=torch.bool), persistent=False)

    def weights(self, tokens):
        query, key = self.query_key(self.normalize(tokens)).chunk(2, dim=-1)
        logits = query @ key.transpose(-2, -1) / math.sqrt(CHANNELS)
        return logits.masked_fill(self.diagonal, -torch.inf).softmax(dim=-1)

    def forward(self, tokens):
        return self.weights(tokens) @ self.value(tokens)


class ReceivedSpectralPeer(nn.Module):
    """Predict private and peer-assisted edits in a common fractional carrier frame."""

    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Conv1d(6, CHANNELS, 7, padding=3, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(CHANNELS, CHANNELS, 7, dilation=4, padding=12, padding_mode='circular'), nn.SiLU(),
        )
        self.peer = SpectralPeerMix()
        self.private = nn.Conv1d(CHANNELS, 2, 1)
        self.joint = nn.Sequential(
            nn.Conv1d(2 * CHANNELS, CHANNELS, 5, padding=2, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(CHANNELS, 2, 1),
        )
        for head in (self.private, self.joint[-1]):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.register_buffer('chirp', nominal_chirp(), persistent=False)
        time = (torch.arange(CHIRP_POINTS) - (CHIRP_POINTS - 1) / 2) / CHIRP_POINTS
        self.register_buffer('time', time, persistent=False)

    constrain = staticmethod(constrain_received_edit)

    def carrier(self, dechirped):
        spectrum = torch.fft.fft(dechirped, norm='ortho')
        peak = spectrum.abs().argmax(-1, keepdim=True)
        left, center, right = (spectrum.gather(-1, (peak + k) % CHIRP_POINTS) for k in (-1, 0, 1))
        curvature = 2 * center - left - right
        fraction = ((left - right) * curvature.conj()).real / curvature.abs().square().clamp_min(1e-12)
        signed_bin = (peak + CHIRP_POINTS // 2) % CHIRP_POINTS - CHIRP_POINTS // 2
        phase = (2 * torch.pi) * (signed_bin + fraction.clamp(-.5, .5)) * self.time
        tone = torch.polar(torch.ones_like(phase), phase)
        amplitude = (dechirped * tone.conj()).mean(-1, keepdim=True)
        gain = amplitude.abs()
        return tone * torch.where(gain > 1e-8, amplitude / gain.clamp_min(1e-8), 1.), gain

    def forward(self, observed, anchor, removed):
        baseline = anchor.unflatten(-1, (CHIRPS, CHIRP_POINTS)) * self.chirp.conj()
        noise = removed.reshape_as(baseline) * self.chirp.conj()
        tone, gain = self.carrier(baseline)
        sigma = (offband_power(observed) / math.log(2)).clamp_min(1e-5).sqrt()[:, None, None]
        spectrum = [torch.fft.fft(x * tone.conj(), norm='ortho') / sigma for x in (baseline, noise)]
        level = sigma.log().expand_as(baseline.real)
        amplitude = (gain / sigma).log1p().expand_as(level)
        context = torch.stack((level, amplitude), dim=-2).flatten(0, 1)
        local = self.encode(torch.cat((*(pair(x.flatten(0, 1)).asinh() for x in spectrum), context), dim=1))
        tokens = local.unflatten(0, (len(anchor), CHIRPS)).permute(0, 3, 1, 2)
        peer = self.peer(tokens).permute(0, 2, 3, 1).reshape_as(local)
        private = self.private(local).tanh()
        joint = self.joint(torch.cat((local, peer), dim=1)).tanh()

        def restore(coordinates):
            residual = torch.fft.ifft(complex_iq(coordinates).reshape_as(baseline), norm='ortho')
            edit = (residual * sigma * tone * self.chirp).flatten(-2)
            return anchor + self.constrain(edit, anchor, removed)

        return restore(private), restore(private + joint)
