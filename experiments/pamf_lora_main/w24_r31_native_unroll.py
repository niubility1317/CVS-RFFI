"""Two-stage native LoRa recovery with explicit prior and observation solves."""

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_restoration.models import Block, complex_iq, pair
from .w24_observation_residual import CHIRP_POINTS, nominal_chirp, offband_power, peer_reference
from .w24_r31_native_transfer import realize_edit


UNROLL_ARMS = {'native_unroll_diagonal': False, 'native_unroll_coupled': True}
CHIRPS = 8
BANDS = 16
BAND_POINTS = CHIRP_POINTS // BANDS


class Stage(NamedTuple):
    edit: torch.Tensor
    observation: torch.Tensor
    prior: torch.Tensor


def band_power(spectrum):
    return spectrum.abs().square().mean(-1)


def chirp_laplacian(bands):
    """Symmetric graph of measured inter-chirp spectral coherence per band."""
    signals = bands.transpose(1, 2)
    cross = signals @ signals.mH
    energy = cross.diagonal(dim1=-2, dim2=-1).real
    pair_power = energy.unsqueeze(-1) * energy.unsqueeze(-2)
    coherence = (cross.abs().square() / pair_power.clamp_min(1e-10)).clamp_max(1.)
    off_diagonal = ~torch.eye(CHIRPS, device=bands.device, dtype=torch.bool)
    affinity = coherence * off_diagonal / (CHIRPS - 1)
    return affinity.sum(-1).diag_embed() - affinity


def consistency_solve(measurement, prior, observation_precision, prior_precision, coupling=None):
    """Minimize weighted IQ consistency plus a positive spectral prior cost."""
    precision = observation_precision + prior_precision
    running_residual = observation_precision[..., None] * (measurement - prior)
    if coupling is None:
        return prior + running_residual / precision[..., None]
    matrix = precision.transpose(1, 2).diag_embed() + coupling
    solution = torch.linalg.solve(matrix.to(prior.dtype), running_residual.transpose(1, 2))
    return prior + solution.transpose(1, 2)


class JointTemporalPrior(nn.Module):
    """Encode native intervals and exchange evidence across the eight chirps."""

    def __init__(self, channels=14):
        super().__init__()
        self.local = Block(channels, 32)
        self.reduce = nn.Conv1d(32, 64, 8, stride=4, padding=2)
        self.mid = Block(64, 64)
        self.compress = nn.Conv1d(64, 96, 8, stride=4, padding=2)
        self.deep = Block(96, 96, dilation=2)
        self.norm = nn.LayerNorm(96)
        self.peer = nn.MultiheadAttention(96, 4, batch_first=True)
        self.mid_decode = Block(160, 64)
        self.full_decode = Block(96, 32)
        self.direct = nn.Conv1d(32, 4, 1)
        nn.init.normal_(self.direct.weight, std=.003)
        nn.init.zeros_(self.direct.bias)

    def forward(self, fields):
        full = self.local(fields.flatten(0, 1))
        middle = self.mid(self.reduce(full))
        coarse = self.deep(self.compress(middle))
        channels, sites = coarse.shape[-2:]
        chirps = coarse.unflatten(0, fields.shape[:2]).permute(0, 3, 1, 2).flatten(0, 1)
        features = self.norm(chirps)
        mixed, _ = self.peer(features, features, features, need_weights=False)
        joint = (chirps + .5 * mixed).reshape(len(fields), sites, CHIRPS, channels)
        joint = joint.permute(0, 2, 3, 1).flatten(0, 1)
        mid_upsampled = F.interpolate(joint, size=middle.shape[-1], mode='linear', align_corners=False)
        mid = self.mid_decode(torch.cat((mid_upsampled, middle), dim=1))
        fine = F.interpolate(mid, size=full.shape[-1], mode='linear', align_corners=False)
        return self.direct(self.full_decode(torch.cat((fine, full), dim=1))).unflatten(0, fields.shape[:2])


class NativeDuraUnroll(nn.Module):
    """Use two shared proximal stages, each with an explicit spectral IQ solve."""

    def __init__(self, *, coupled):
        super().__init__()
        self.coupled = coupled
        self.wave = JointTemporalPrior()
        self.precision = nn.Sequential(nn.Linear(6, 24), nn.SiLU(), nn.Linear(24, 3))
        nn.init.normal_(self.precision[-1].weight, std=.008)
        nn.init.zeros_(self.precision[-1].bias)
        self.register_buffer('chirp', nominal_chirp(), persistent=False)
        self.register_buffer('sample', torch.arange(CHIRP_POINTS, dtype=torch.float32), persistent=False)

    def frame(self, base):
        dechirped = base * self.chirp.conj()
        increment = (dechirped[..., 1:] * dechirped[..., :-1].conj()).sum(-1, keepdim=True)
        phase = torch.angle(increment) * self.sample
        carrier = torch.polar(torch.ones_like(phase), phase)
        dc = (dechirped * carrier.conj()).mean(-1, keepdim=True)
        dc_phase = torch.polar(torch.ones_like(dc.real), torch.angle(dc))
        return self.chirp * carrier * dc_phase

    @staticmethod
    def spectrum(wave):
        return torch.fft.fft(wave, norm='ortho').unflatten(-1, (BANDS, BAND_POINTS))

    def stages(self, observed, anchor, base, old, radius, active):
        raw, r31, reference = (wave.unflatten(-1, (CHIRPS, CHIRP_POINTS)) for wave in (observed, anchor, base))
        frame = self.frame(reference)
        measurement, r31_frame, baseline = (wave * frame.conj() for wave in (raw, r31, reference))
        sigma = (offband_power(observed) / math.log(2.)).clamp_min(1e-5).sqrt()[:, None, None]
        level = sigma.log().expand_as(baseline.real)
        position = ((self.sample - (CHIRP_POINTS - 1) / 2) / ((CHIRP_POINTS - 1) / 2)).abs().expand_as(level)
        peer, reliability = peer_reference(measurement)
        observed_bands = self.spectrum(measurement / sigma)
        base_bands = self.spectrum(baseline / sigma)
        laplacian = chirp_laplacian(base_bands) if self.coupled else None
        current = baseline
        results = []
        for step in (0., 1.):
            cues = (measurement - baseline, current - baseline, peer - current, baseline, r31_frame - baseline)
            iq = torch.stack(cues, dim=2) / sigma.unsqueeze(2)
            stage = torch.full_like(level, step)
            flags = torch.stack((level, reliability, position, stage), dim=2)
            fields = torch.cat((iq.real.asinh(), iq.imag.asinh(), flags), dim=2)
            raw_update = (self.wave(fields).tanh() * (2. * sigma.unsqueeze(2))).unbind(2)
            observation = baseline - torch.complex(*raw_update[:2])
            prior = current + torch.complex(*raw_update[2:])
            observation_bands = self.spectrum(observation / sigma)
            prior_bands = self.spectrum(prior / sigma)
            band_cues = tuple(band_power(wave).log1p() for wave in (observed_bands - observation_bands,
                              prior_bands - observation_bands, prior_bands, base_bands))
            band_level = sigma.log().expand_as(band_cues[0])
            spectral_stage = torch.full_like(band_level, step)
            logits = self.precision(torch.stack((*band_cues, band_level, spectral_stage), dim=-1))
            observed_weight, prior_weight, graph_weight = (.08 + F.softplus(logits)).unbind(-1)
            coupling = None
            if laplacian is not None:
                coupling = (.5 * graph_weight.mean(1))[:, :, None, None] * laplacian
            combined = consistency_solve(observation_bands, prior_bands, observed_weight, prior_weight, coupling)
            actual = torch.fft.ifft(combined.flatten(-2), norm='ortho') * sigma
            proposal = (actual * frame).flatten(-2) - base
            edit = realize_edit(proposal, base, old, radius, active)
            current = (base + edit).reshape_as(baseline) * frame.conj()
            results.append(Stage(edit, (observation * frame).flatten(-2), (prior * frame).flatten(-2)))
        return tuple(results)

    def forward(self, observed, anchor, base, old, radius, active):
        return self.stages(observed, anchor, base, old, radius, active)[-1].edit
