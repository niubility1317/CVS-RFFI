"""Combine a dependable native endpoint with a complementary standalone restorer."""

from typing import NamedTuple

import torch
from torch import nn

from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_lora_main.unified_observable_repair import align_unit
from experiments.pamf_restoration.models import complex_iq, pair


SEGMENTS = 32
HEADS = 5
NO_SWITCH = 1.1
READOUTS = ('quarter_blend', 'ranked_switch', 'calibrated_switch')
ARMS = READOUTS[1:]


class Evidence(NamedTuple):
    time: torch.Tensor
    frequency: torch.Tensor
    relative_levels: torch.Tensor


def segment_evidence(wave):
    blocks = wave.unflatten(-1, (SEGMENTS, -1))
    powers = blocks.abs().square().mean(-1)
    observed, reference, alternate = blocks.unbind(1)
    cross = torch.stack((observed * reference.conj(), observed * alternate.conj(),
                         reference * alternate.conj()), dim=1).mean(-1)
    a, b, c = powers.unbind(1)
    coherence = cross / torch.stack((a*b, a*c, b*c), dim=1).clamp_min(1.e-10).sqrt()
    return torch.cat((powers.log1p(), coherence.real.clamp(-1., 1.), coherence.imag.clamp(-1., 1.)), dim=1)


def waveform_evidence(received, strong, independent):
    waves = torch.stack((received, strong, independent), dim=1)
    sizes = rms(waves)
    z = waves / sizes
    levels = (sizes[:, 1:, 0] / sizes[:, :1, 0]).log().clamp(-8., 8.)
    return Evidence(segment_evidence(z), segment_evidence(torch.fft.fft(z, norm='ortho')), levels)


def quarter_wave(strong, independent):
    scale = rms(strong)
    aligned = scale * align_unit(independent, strong / scale)
    return strong + .25 * (aligned - strong)


class PacketRisk(nn.Module):
    def __init__(self):
        super().__init__()
        def encoder():
            return nn.Sequential(nn.Conv1d(9, 24, 5, padding=2), nn.SiLU(),
                                 nn.Conv1d(24, 24, 5, padding=2), nn.SiLU())
        self.time_encoder = encoder()
        self.frequency_encoder = encoder()
        self.head = nn.Sequential(nn.Linear(98, 40), nn.SiLU(), nn.Linear(40, 6))

    def forward(self, inputs):
        time = self.time_encoder(inputs.time)
        frequency = self.frequency_encoder(inputs.frequency)
        pooled = torch.cat((time.mean(-1), time.amax(-1), frequency.mean(-1), frequency.amax(-1),
                            inputs.relative_levels), dim=1)
        return self.head(pooled).unflatten(1, (2, 3))


def route_choices(probabilities, threshold):
    """Class indices zero and two represent harm and repair, respectively."""
    benefit = probabilities[..., 2] - probabilities[..., 0]
    best, index = benefit.max(dim=1)
    return torch.where(best > threshold, index + 1, 0)


class NativeComplementRouter(nn.Module):
    """A single IQ-only wrapper. The recognition model is only a source-training teacher."""

    def __init__(self, fixed, independent, anchor):
        super().__init__()
        if anchor not in (1, 2):
            raise ValueError('Expected a frozen lawful strong branch')
        self.fixed = fixed.eval().requires_grad_(False)
        self.independent = independent.eval().requires_grad_(False)
        self.register_buffer('local_reference', torch.tensor(anchor == 1))
        self.heads = nn.ModuleList(PacketRisk() for _ in range(HEADS))
        self.register_buffer('thresholds', torch.full((2,), NO_SWITCH))

    def proposals(self, raw, strong):
        alternate = self.independent.restore(raw).restored
        mixed = quarter_wave(strong, alternate)
        return torch.stack((strong, mixed, alternate), dim=1), waveform_evidence(raw, strong, alternate)

    def probabilities(self, features):
        return torch.stack([head(features).softmax(-1) for head in self.heads]).mean(0)

    def readouts(self, raw, strong):
        waves, features = self.proposals(raw, strong)
        probabilities = self.probabilities(features)
        rank, risk = (route_choices(probabilities, cut) for cut in self.thresholds.unbind())
        rows = torch.arange(len(raw), device=raw.device)
        valid = waves.isfinite().all() & probabilities.isfinite().all()
        return waves[:, 1], waves[rows, rank], waves[rows, risk], rank, risk, valid

    def forward(self, native):
        validate_native_iq(native)
        paired = native.ndim == 3
        raw = complex_iq(native) if paired else native
        branches, valid = self.fixed.accelerated_branches(raw)
        strong = torch.where(self.local_reference, branches.local, branches.posterior)
        _, _, restored, _, _, checks = self.readouts(raw, strong)
        if not bool(valid & checks):
            raise FloatingPointError('Nonfinite native complement routing')
        return pair(restored) if paired else restored
