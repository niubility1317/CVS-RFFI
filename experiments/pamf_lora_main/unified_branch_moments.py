"""Fuse correlated recovery errors by solving a local complex ridge system."""

from typing import NamedTuple

import torch
from torch import nn

from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_observable_repair import align_unit
from experiments.pamf_lora_main.unified_overlap_spectral import WINDOW, frame, overlap
from experiments.pamf_restoration.models import zero_output


BAND_SIZE = 8
RIDGE = .15
RMS_LIMIT = .18


class LocalGeometry(NamedTuple):
    scale: torch.Tensor
    anchor: torch.Tensor
    basis: torch.Tensor
    power: torch.Tensor
    cross: torch.Tensor
    features: torch.Tensor


def cross_moments(basis, residual):
    return (basis.conj() * residual.unsqueeze(-1)).mean(-2)


def mixing_coefficients(power, cross, moments):
    """Solve (DᴴD + λI)c = Dᴴe for two correlated complex directions."""
    first, second = (power + RIDGE).unbind(-1)
    left, right = moments.unbind(-1)
    determinant = (first * second - cross.abs().square()).clamp_min(RIDGE**2)
    return torch.stack((second * left - cross * right, first * right - cross.conj() * left), -1) / determinant.unsqueeze(-1)


class BranchMomentFusion(nn.Module):
    """Estimate useful innovations from both frozen branches in their shared frame."""

    def __init__(self):
        super().__init__()
        self.register_buffer('window', torch.hann_window(WINDOW, periodic=True).sqrt(), persistent=False)
        self.encoder = nn.Sequential(
            nn.Conv2d(11, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(),
        )
        self.output = zero_output(nn.Conv2d(72, 4, 1))

    def bands(self, wave):
        return torch.fft.fft(frame(wave, self.window), norm='ortho').unflatten(-1, (-1, BAND_SIZE))

    def prepare(self, received, reference, alternate):
        scale = rms(reference)
        unit = reference / scale
        anchor = self.bands(unit)
        observed_delta = self.bands(align_unit(received, unit)) - anchor
        alternate_delta = self.bands(align_unit(alternate, unit)) - anchor
        differences = torch.stack((observed_delta, alternate_delta), -1)
        energy = differences.abs().square().mean(-2)
        basis = differences / (energy + .04).sqrt().unsqueeze(-2)
        power = basis.abs().square().mean(-2)
        cross = (basis[..., 0].conj() * basis[..., 1]).mean(-1)
        anchor_power = anchor.abs().square().mean(-1)
        anchor_relation = cross_moments(basis, anchor / (anchor_power + .04).sqrt().unsqueeze(-1))
        amplitude_ratios = [(rms(wave) / scale).log1p().unsqueeze(-1).expand_as(anchor_power)
                            for wave in (received, alternate)]
        features = torch.stack((anchor_power.log1p(), *energy.log1p().unbind(-1), cross.real, cross.imag,
                                *anchor_relation.real.unbind(-1), *anchor_relation.imag.unbind(-1),
                                *amplitude_ratios), 1)
        return LocalGeometry(scale, anchor, basis, power, cross, features.clamp(-8., 8.))

    def moments(self, features):
        hidden = self.encoder(features)
        time = hidden.mean(2, keepdim=True).expand_as(hidden)
        frequency = hidden.mean(3, keepdim=True).expand_as(hidden)
        real, imag = self.output(torch.cat((hidden, time, frequency), 1)).movedim(1, -1).chunk(2, -1)
        return torch.complex(real, imag)

    def target(self, context, reference, clean):
        clean = align_unit(clean, reference / context.scale)
        return cross_moments(context.basis, self.bands(clean) - context.anchor)

    def synthesize(self, reference, context, moments, *, correlated=True):
        cross = context.cross if correlated else torch.zeros_like(context.cross)
        coeff = mixing_coefficients(context.power, cross, moments)
        spectral_edit = (context.basis * coeff.unsqueeze(-2)).sum(-1).flatten(-2)
        edit = overlap(torch.fft.ifft(spectral_edit, norm='ortho'), self.window)
        edit = edit * (RMS_LIMIT / rms(edit)).clamp_max(1.)
        return reference + context.scale * edit

    def readouts(self, received, reference, alternate):
        context = self.prepare(received, reference, alternate)
        moments = self.moments(context.features)
        return (self.synthesize(reference, context, moments, correlated=False),
                self.synthesize(reference, context, moments))

    def forward(self, received, reference, alternate):
        context = self.prepare(received, reference, alternate)
        return self.synthesize(reference, context, self.moments(context.features))
