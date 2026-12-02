"""Learn independent signed amplitude corrections on the strong branch's phase grid."""

from typing import NamedTuple

import torch
from torch import nn

from experiments.pamf_lora_main.unified_envelope_preservation import cap_amplitude, split_amplitude_edit
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_local_detail import LocalDetailFusion
from experiments.pamf_lora_main.unified_observable_repair import align_unit
from experiments.pamf_lora_main.unified_overlap_spectral import frame, overlap
from experiments.pamf_restoration.models import zero_output


class RadialContext(NamedTuple):
    reference: torch.Tensor
    prior: torch.Tensor
    observed: torch.Tensor
    alternate: torch.Tensor
    features: torch.Tensor


class RadialProposalFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.parent = LocalDetailFusion().requires_grad_(False)
        self.proposal = nn.Sequential(
            nn.Conv1d(11, 24, 3, padding=1), nn.SiLU(),
            nn.Conv1d(24, 24, 3, padding=2, dilation=2), nn.SiLU(),
            zero_output(nn.Conv1d(24, 2, 1)),
        )

    @property
    def window(self):
        return self.parent.envelope.window

    def prepare(self, received, reference, alternate):
        context = self.parent.prepare(received, reference, alternate)
        _, ratio = self.parent.strengths(context)
        prior = self.parent.apply(context, ratio)

        scale = rms(reference)
        unit = reference / scale
        measured = align_unit(received, unit)
        other = align_unit(alternate, unit)
        baseline = (unit.abs() + .1).log()
        directions = []
        for wave in (measured, other):
            contrast = (wave.abs() + .1).log() - baseline
            edit = .18 * reference * (contrast / .35).tanh()
            _, detail = split_amplitude_edit(reference, edit, self.window)
            directions.append(detail)

        observed, alternate = directions
        values = torch.stack((unit, measured-unit, other-unit, 20.*(prior-reference)/scale,
                              20.*observed/scale, 20.*alternate/scale), 1)
        windows = frame(values, self.window)
        energy = windows.abs().square().mean(-1)

        def agreement(left, right):
            dot = (windows[:, left].conj() * windows[:, right]).mean(-1)
            return dot / ((energy[:, left] + .01) * (energy[:, right] + .01)).sqrt()

        contrast = agreement(1, 2)
        radial = [agreement(a, b).real for a, b in ((3, 4), (3, 5), (4, 5))]
        features = torch.stack((*energy.log1p().unbind(1), contrast.real, contrast.imag, *radial), 1)
        return RadialContext(reference, prior, observed, alternate, features.clamp(-8., 8.))

    def propose(self, context):
        weight = .5 * self.proposal(context.features).tanh()
        coefficients = [overlap(c.unsqueeze(-1) * self.window, self.window) for c in weight.unbind(1)]
        update = context.prior - context.reference
        first = update + context.observed * coefficients[0]
        second = first + context.alternate * coefficients[1]
        return cap_amplitude(context.reference, first), cap_amplitude(context.reference, second)

    def readouts(self, received, reference, alternate):
        return self.propose(self.prepare(received, reference, alternate))

    def forward(self, received, reference, alternate):
        return self.readouts(received, reference, alternate)[1]
