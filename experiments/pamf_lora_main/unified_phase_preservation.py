"""Preserve the strong branch's native phase while correcting its amplitude."""

import torch
from torch import nn

from experiments.pamf_lora_main.unified_branch_moments import BranchMomentFusion
from experiments.pamf_lora_main.unified_inherited_fusion import rms


GAIN_LIMIT = .22
PHASE_LIMIT = .14
AMPLITUDE_RMS_LIMIT = .04
PHASE_RMS_LIMIT = .04


def polar_counterfactuals(reference, edited):
    """Isolate the old edit's amplitude and phase with the other coordinate held fixed."""
    power = reference.abs()
    magnitude = edited.abs()
    tiny = torch.finfo(power.dtype).tiny
    updated_phase = edited / magnitude.clamp_min(tiny)
    anchor_phase = torch.where(power > 0., reference / power.clamp_min(tiny), updated_phase)
    updated_phase = torch.where(magnitude > 0., updated_phase, anchor_phase)
    return anchor_phase * magnitude, updated_phase * power


def bounded_polar_edit(reference, direction):
    scale = rms(reference)
    relative = direction * reference.conj() / (reference.abs().square() + (.15 * scale).square())
    gain = GAIN_LIMIT * (relative.real / GAIN_LIMIT).tanh()
    amplitude_edit = reference * gain
    amplitude_edit = amplitude_edit * (AMPLITUDE_RMS_LIMIT * scale / rms(amplitude_edit)).clamp_max(1.)
    stable = reference + amplitude_edit

    angle = PHASE_LIMIT * (relative.imag / PHASE_LIMIT).tanh()
    angle = angle * (PHASE_RMS_LIMIT * scale / rms(stable * angle)).clamp_max(1.)
    rotated = stable * torch.polar(torch.ones_like(angle), angle)
    return stable, rotated


class PhasePreservingFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.proposal = BranchMomentFusion()

    def readouts(self, received, reference, alternate):
        proposal = self.proposal(received, reference, alternate)
        return bounded_polar_edit(reference, proposal - reference)

    def forward(self, received, reference, alternate):
        stable, _ = self.readouts(received, reference, alternate)
        return stable
