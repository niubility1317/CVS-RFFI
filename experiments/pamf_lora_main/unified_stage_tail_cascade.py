"""Compose controlled stage restoration with a positive terminal gain."""

from typing import NamedTuple

import torch
from torch import nn

from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_overlap_spectral import frame
from experiments.pamf_restoration.models import zero_output


class CascadeContext(NamedTuple):
    reference: torch.Tensor
    staged: torch.Tensor
    terminal: torch.Tensor
    features: torch.Tensor


def stage_transfer(reference, staged, amplitude, phase):
    """Interpolate magnitude and shortest phase motion independently."""
    a, b = reference.abs(), staged.abs()
    stage_unit = staged / torch.where(b > 0., b, 1.)
    unit = torch.where(a > 0., reference / torch.where(a > 0., a, 1.), stage_unit)
    unit = torch.where((a + b) > 0., unit, 1.)
    difference = torch.angle(torch.where(b > 0., stage_unit, unit) * unit.conj())
    adjusted = reference + unit * (amplitude * (b - a))
    return adjusted * torch.polar(torch.ones_like(difference), phase * difference)


def terminal_gain(reference, terminal):
    magnitude = reference.abs()
    return ((terminal.abs() - magnitude) / magnitude.clamp_min(1.e-8)).clamp(-.25, .25)


class StageTailCascade(nn.Module):
    """Stage interpolation acts first; the tail transfers relative gain at its new anchor."""

    def __init__(self, half, tail):
        super().__init__()
        self.stage_branch = half.eval().requires_grad_(False)
        self.tail = tail.eval().requires_grad_(False)
        self.gate = nn.Sequential(
            nn.Conv1d(14, 24, 3, padding=1), nn.SiLU(),
            nn.Conv1d(24, 24, 3, padding=1), nn.SiLU(),
        )
        self.strength = zero_output(nn.Linear(48, 3))

    def prepare(self, received, reference, alternate):
        staged, valid = self.stage_branch.selected(received)
        if not bool(valid):
            raise FloatingPointError('Invalid frozen stage restoration')
        return self.prepare_staged(received, reference, alternate, staged)

    def prepare_staged(self, received, reference, alternate, staged):
        """Build the same features from a stage wave already checked by the caller."""
        original = self.tail.prepare(received, reference, alternate)
        _, ratio = self.tail.strengths(original)
        terminal = self.tail.apply(original, ratio)

        scale = rms(reference)
        a, b = reference / scale, staged / scale
        window = self.tail.envelope.window
        p, q = (frame(wave, window) for wave in (a, b))
        edit = ((q-p).abs().square().mean(-1) * 625.).log1p()
        gain = (25. * frame(b.abs() - a.abs(), window)).mean(-1)
        energy = ((p.abs().square().mean(-1) + .01) * (q.abs().square().mean(-1) + .01)).sqrt()
        aligned = (q * p.conj()).mean(-1) / energy
        features = torch.cat((original.features, torch.stack((edit, gain, aligned.real, aligned.imag), 1)), 1)
        return CascadeContext(reference, staged, terminal, features.clamp(-8., 8.))

    def doses(self, context):
        hidden = self.gate(context.features)
        pooled = torch.cat((hidden.mean(-1), hidden.amax(-1)), 1)
        return self.strength(pooled).sigmoid()

    def render(self, context):
        amplitude, phase, tail = self.doses(context).split(1, 1)
        staged = stage_transfer(context.reference, context.staged, amplitude, phase)
        return staged, staged * (1. + tail * terminal_gain(context.reference, context.terminal))

    def readouts(self, received, reference, alternate):
        return self.render(self.prepare(received, reference, alternate))

    def forward(self, received, reference, alternate):
        return self.readouts(received, reference, alternate)[1]
