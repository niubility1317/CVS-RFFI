"""Apply a phase-preserving edit mainly to the slow native amplitude envelope."""

import torch
from torch import nn

from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_overlap_spectral import WINDOW, frame, overlap
from experiments.pamf_lora_main.unified_phase_preservation import AMPLITUDE_RMS_LIMIT, PhasePreservingFusion


DETAIL_SHARE = .25


def split_amplitude_edit(reference, amplitude_edit, window):
    """Decompose a positive real gain by anchor-energy-weighted overlap averaging."""
    scale = rms(reference)
    unit = reference / scale
    power = unit.abs().square()
    signed_power = (unit.conj() * (amplitude_edit / scale)).real
    denominator = (frame(power, window) * window).sum(-1)
    numerator = (frame(signed_power, window) * window).sum(-1)
    local_gain = numerator / denominator.clamp_min(1.e-8)
    slow_gain = overlap(local_gain.unsqueeze(-1) * window, window)
    smooth = reference * slow_gain
    return smooth, amplitude_edit - smooth


def cap_amplitude(reference, edit):
    return reference + edit * (AMPLITUDE_RMS_LIMIT * rms(reference) / rms(edit)).clamp_max(1.)


class EnvelopePreservingFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.phase_preserving = PhasePreservingFusion()
        self.register_buffer('window', torch.hann_window(WINDOW, periodic=True).sqrt(), persistent=False)

    def components(self, received, reference, alternate):
        full = self.phase_preserving(received, reference, alternate) - reference
        return split_amplitude_edit(reference, full, self.window)

    def readouts(self, received, reference, alternate):
        smooth, detail = self.components(received, reference, alternate)
        return cap_amplitude(reference, smooth), cap_amplitude(reference, smooth + DETAIL_SHARE * detail)

    def forward(self, received, reference, alternate):
        smooth, _ = self.components(received, reference, alternate)
        return cap_amplitude(reference, smooth)
