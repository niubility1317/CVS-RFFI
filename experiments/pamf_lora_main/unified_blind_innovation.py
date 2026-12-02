"""Fuse a center-blind IQ prediction residual with the native recovery branches."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_observable_repair import align_unit
from experiments.pamf_restoration.models import zero_output


LAGS = (1, 2, 4, 8)
RMS_LIMIT = .12


def shifted_context(received):
    before = [F.pad(received[:, :-lag], (lag, 0)) for lag in LAGS]
    after = [F.pad(received[:, lag:], (0, lag)) for lag in LAGS]
    return torch.stack((*before, *after), dim=1)


def neighbor_average(taps):
    position = torch.arange(taps.shape[-1], device=taps.device)
    neighbors = (position > 0).to(taps.real.dtype) + (position < taps.shape[-1]-1)
    return (taps[:, 0] + taps[:, len(LAGS)]) / neighbors


class BlindComplexPredictor(nn.Module):
    """Predict each value using only raw samples at nonzero offsets."""

    def __init__(self):
        super().__init__()
        directions = 2 * len(LAGS)
        self.taps = nn.Sequential(
            nn.Conv1d(3*directions+1, 24, 1), nn.SiLU(),
            nn.Conv1d(24, 24, 1), nn.SiLU(),
            zero_output(nn.Conv1d(24, 2*directions, 1)),
        )

    def forward(self, received):
        neighbors = shifted_context(received)
        average = neighbor_average(neighbors)
        power = neighbors.abs().square()
        local = power.mean(1, keepdim=True)
        denominator = local.clamp_min(1.e-8)
        normalized_power = (power / denominator).log1p()
        relation = neighbors * average[:, None].conj() / denominator
        features = torch.cat((normalized_power, relation.real, relation.imag, local.log1p()), dim=1)
        real, imag = (.25 * self.taps(features).tanh()).chunk(2, dim=1)
        correction = (torch.complex(real, imag) * neighbors).sum(1)
        return average + correction


class InnovationContext(NamedTuple):
    reference: torch.Tensor
    scale: torch.Tensor
    direction: torch.Tensor
    features: torch.Tensor


class BlindInnovationFusion(nn.Module):
    """Predict a noncentral waveform, then learn its safe contribution to the strong path."""

    def __init__(self):
        super().__init__()
        self.predictor = BlindComplexPredictor()
        self.dose = nn.Sequential(
            nn.Conv1d(11, 24, 5, padding=2), nn.SiLU(),
            nn.Conv1d(24, 24, 3, padding=2, dilation=2), nn.SiLU(),
            zero_output(nn.Conv1d(24, 1, 1)),
        )

    def prepare(self, received, reference, alternate):
        scale = rms(reference)
        raw_scale = rms(received)
        anchor, raw = reference / scale, received / raw_scale
        correlation = (anchor * raw.conj()).mean(-1, keepdim=True)
        strength = correlation.abs().clamp(0., 1.)
        rotation = torch.where(strength > 1.e-6, correlation / strength.clamp_min(1.e-6), 0.)
        direction = (self.predictor(received) - received) * (rotation / raw_scale)
        raw = raw * rotation
        other = align_unit(alternate, anchor)
        deltas = raw - anchor, other - anchor
        power = [x.abs().log1p() for x in (anchor, raw, other, direction)]
        relations = [direction * x.conj() for x in (anchor, *deltas)]
        features = torch.stack((*power, *(value for z in relations for value in (z.real, z.imag)),
                                strength.expand_as(anchor.real)), dim=1).clamp(-8., 8.)
        return InnovationContext(reference, scale, direction, features)

    def render(self, context):
        gain = .5 * (self.dose(context.features).squeeze(1) - 2.).sigmoid()
        edit = gain * context.direction
        edit = edit * (RMS_LIMIT / rms(edit)).clamp_max(1.)
        anchor = context.reference / context.scale
        amplitude = anchor.abs()
        unit = anchor / amplitude.clamp_min(1.e-8)
        amplitude_edit = (edit * unit.conj()).real.clamp(-.45*amplitude, .45*amplitude)
        return context.reference + context.scale * (amplitude_edit * unit), context.reference + context.scale * edit

    def readouts(self, received, reference, alternate):
        return self.render(self.prepare(received, reference, alternate))

    def forward(self, received, reference, alternate):
        return self.readouts(received, reference, alternate)[1]
