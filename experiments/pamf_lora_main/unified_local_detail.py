"""Choose how much of a frozen, phase-preserving amplitude edit to apply locally."""

import math
from typing import NamedTuple

import torch
from torch import nn

from experiments.pamf_lora_main.unified_envelope_preservation import (
    DETAIL_SHARE, EnvelopePreservingFusion, cap_amplitude,
)
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_observable_repair import align_unit
from experiments.pamf_lora_main.unified_overlap_spectral import frame, overlap
from experiments.pamf_restoration.models import zero_output


class DetailContext(NamedTuple):
    reference: torch.Tensor
    smooth: torch.Tensor
    detail: torch.Tensor
    features: torch.Tensor


class LocalDetailFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.envelope = EnvelopePreservingFusion().requires_grad_(False)
        self.gate = nn.Sequential(
            nn.Conv1d(10, 16, 3, padding=1), nn.SiLU(),
            nn.Conv1d(16, 16, 3, padding=1), nn.SiLU(),
            zero_output(nn.Conv1d(16, 1, 1)),
        )

    def prepare(self, received, reference, alternate):
        slow, detail = self.envelope.components(received, reference, alternate)
        scale = rms(reference)
        unit = reference / scale
        received_error = align_unit(received, unit) - unit
        alternate_error = align_unit(alternate, unit) - unit
        channels = torch.stack((unit, received_error, alternate_error, 25. * slow / scale, 25. * detail / scale), 1)
        windows = frame(channels, self.envelope.window)
        energy = windows.abs().square().mean(-1)

        def agreement(left, right):
            cross = (windows[:, left].conj() * windows[:, right]).mean(-1)
            return cross / ((energy[:, left] + .01) * (energy[:, right] + .01)).sqrt()

        branch_agreement = agreement(1, 2)
        support = (agreement(4, direction).real for direction in (1, 2, 3))
        context = torch.stack((*energy.log1p().unbind(1), branch_agreement.real, branch_agreement.imag, *support), 1)
        return DetailContext(reference, slow, detail, context.clamp(-8., 8.))

    def strengths(self, context):
        logits = self.gate(context.features).squeeze(1)
        windows = (logits + math.log(DETAIL_SHARE / (1. - DETAIL_SHARE))).sigmoid()
        window = self.envelope.window
        offset = overlap((windows - DETAIL_SHARE).unsqueeze(-1) * window, window)
        local = (DETAIL_SHARE + offset).clamp(0., 1.)
        energy = context.detail.abs().square()
        average = DETAIL_SHARE + ((local - DETAIL_SHARE) * energy).sum(-1, keepdim=True) / energy.sum(-1, keepdim=True).clamp_min(1.e-12)
        return local, average

    @staticmethod
    def apply(context, strength):
        edit = context.smooth + strength * context.detail
        return cap_amplitude(context.reference, edit)

    def readouts(self, received, reference, alternate):
        context = self.prepare(received, reference, alternate)
        local, average = self.strengths(context)
        return self.apply(context, average), self.apply(context, local)

    def forward(self, received, reference, alternate):
        context = self.prepare(received, reference, alternate)
        local, _ = self.strengths(context)
        return self.apply(context, local)
