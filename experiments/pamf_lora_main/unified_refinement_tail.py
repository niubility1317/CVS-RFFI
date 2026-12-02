"""Fuse a frozen refinement graft and a positive native terminal gain."""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_stage_tail_cascade import terminal_gain


WINDOW = 33


def local_mean(value):
    return F.avg_pool1d(value[:, None], WINDOW, stride=1, padding=WINDOW//2, count_include_pad=False)[:, 0]


def combine(reference, refined, terminal):
    """Limit opposing local amplitude changes while retaining the refinement phase."""
    scale = rms(reference)
    magnitude = reference.abs()
    gain = terminal_gain(reference, terminal)
    first = (refined.abs() - magnitude) / scale
    second = gain * magnitude / scale
    opposition = (-first * second).clamp_min(0.)
    energy = local_mean(first.square() + second.square())
    keep = 1. - (2. * local_mean(opposition) / energy.clamp_min(1.e-12)).clamp(0., 1.)
    return refined * (1. + gain), refined * (1. + keep * gain), keep


class RefinementTail(nn.Module):
    """Both native formats use the same frozen stages and pointwise rule."""

    def __init__(self, refinement, tail):
        super().__init__()
        self.refinement = refinement.eval().requires_grad_(False)
        self.tail = tail.eval().requires_grad_(False)

    def terminal_wave(self, received, reference, alternate):
        context = self.tail.prepare(received, reference, alternate)
        _, strength = self.tail.strengths(context)
        return self.tail.apply(context, strength)

    def readouts(self, received, reference, alternate):
        refined, valid = self.refinement.selected(received)
        terminal = self.terminal_wave(received, reference, alternate)
        plain, damped, keep = combine(reference, refined, terminal)
        valid = valid & plain.isfinite().all() & damped.isfinite().all() & keep.isfinite().all()
        return plain, damped, keep, valid

    def forward(self, received, reference, alternate):
        _, output, _, valid = self.readouts(received, reference, alternate)
        if not bool(valid):
            raise FloatingPointError('Invalid native refinement-tail restoration')
        return output
