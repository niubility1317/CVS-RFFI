"""Packet-controlled strength for the frozen overlapped spectral recovery."""

from typing import NamedTuple

import torch
from torch import nn

from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_overlap_spectral import RMS_LIMIT, overlap
from experiments.pamf_restoration.models import zero_output


class DoseContext(NamedTuple):
    reference: torch.Tensor
    scale: torch.Tensor
    amplitude: torch.Tensor
    quadrature: torch.Tensor
    features: torch.Tensor


def coherence(a, b):
    scale = (rms(a) * rms(b)).clamp_min(1.e-6)
    value = (a * b.conj()).mean(-1, keepdim=True) / scale
    return value.real, value.imag


def packet_features(raw, anchor, alternate, amplitude, quadrature):
    first, second = raw - anchor, alternate - anchor
    powers = [rms(x).log1p() for x in (raw, alternate, first, second, amplitude, quadrature)]
    relations = ((anchor, raw), (anchor, alternate), (first, amplitude), (first, quadrature),
                 (second, amplitude), (second, quadrature))
    return torch.cat((*powers, *(v for a, b in relations for v in coherence(a, b))), dim=1)


class AdaptiveSpectrumDose(nn.Module):
    """Scale the two original correction components on the same native grid."""

    def __init__(self, spectrum):
        super().__init__()
        self.spectrum = spectrum.eval().requires_grad_(False)
        self.gate = nn.Sequential(
            nn.LayerNorm(18), nn.Linear(18, 32), nn.SiLU(),
            nn.Linear(32, 32), nn.SiLU(), zero_output(nn.Linear(32, 2)),
        )

    def context(self, received, reference, alternate):
        scale, amp, quad = self.spectrum.local_edits(received, reference, alternate)
        amp = overlap(torch.fft.ifft(amp, norm='ortho'), self.spectrum.window)
        quad = overlap(torch.fft.ifft(quad, norm='ortho'), self.spectrum.window)
        features = packet_features(received / scale, reference / scale, alternate / scale, amp, quad)
        return DoseContext(reference, scale, amp, quad, features)

    @staticmethod
    def apply_dose(context, dose):
        amp, quad = dose.unbind(-1)
        edit = context.amplitude * amp[:, None] + context.quadrature * quad[:, None]
        edit = edit * (RMS_LIMIT / rms(edit)).clamp_max(1.)
        return context.reference + context.scale * edit

    def readouts(self, received, reference, alternate):
        context = self.context(received, reference, alternate)
        dose = self.gate(context.features).sigmoid()
        return self.apply_dose(context, torch.full_like(dose, .5)), self.apply_dose(context, dose)

    def forward(self, received, reference, alternate):
        context = self.context(received, reference, alternate)
        return self.apply_dose(context, self.gate(context.features).sigmoid())
