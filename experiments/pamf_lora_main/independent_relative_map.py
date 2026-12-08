"""Standalone packet action-normalized recovery at either native length."""

import torch
from torch import nn

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_lora_main.unified_practical_independent_dura import (
    CompactPacketAction, CompactTimeFrequencyCoarse, RecoveryResult, WIDTHS,
)
from experiments.pamf_lora_main.unified_practical_two_stage import SpectralPriorGuide
from experiments.pamf_r46_cuda_graph.program import StaticAction
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_reception_restore.models import Core
from experiments.pamf_restoration.models import complex_iq, pair


EDIT_LIMIT = .45


def action_power(action, anchor, modeled):
    energy = (action.main.abs().square() + action.image.abs().square()).mean(-1, keepdim=True)
    tap_energy = action.kernel.abs().square().sum(-1, keepdim=True)
    along_anchor = modeled.abs().square().mean(-1, keepdim=True) / rms(anchor).square()
    return torch.maximum(along_anchor, energy * tap_energy).clamp_min(1.e-10)


def solve_edit(action, proposal, power):
    """Two CG updates for (I + A* A / power) delta = proposal."""
    initial = .5 * proposal
    return reused_map(action, proposal, initial, SCALE**2 * power, -action.adjoint(action(initial)))


class IndependentRelativeMap(nn.Module):
    """Estimate an anchor and a receive action from IQ, then learn bounded corrections."""

    def __init__(self):
        super().__init__()
        self.coarse = CompactTimeFrequencyCoarse()
        self.estimator = CompactPacketAction()
        self.priors = nn.ModuleList(Core(incoming=9, widths=WIDTHS) for _ in range(2))
        self.gains = nn.ModuleList(SpectralPriorGuide() for _ in range(2))

    def prepare(self, received):
        scale = rms(received)
        observed = received / scale
        incoming = pair(observed)
        coarse, spectral = self.coarse(incoming)
        action, variance = self.estimator(incoming, coarse, action_factory=StaticAction)
        return observed, incoming, scale, coarse, complex_iq(spectral), action, variance[:, None]

    def refine(self, context, *, relative=True):
        observed, incoming, scale, coarse, spectral, action, variance = context
        anchor = complex_iq(coarse)
        modeled = action(anchor)
        power = action_power(action, anchor, modeled)
        solve_power = power if relative else variance / SCALE**2
        noise = ((variance / power).log().clamp(-18., 6.) / 8.).unsqueeze(-1)
        noise_trace = noise.expand(-1, 1, observed.shape[-1])
        anchor_rms = rms(anchor)
        measured = self.gains[0].spectrum(observed)
        local = self.gains[0].spectrum(spectral)
        current = anchor
        outputs = []
        for stage, (prior, gain) in enumerate(zip(self.priors, self.gains, strict=True)):
            adjoint = action.adjoint(observed - modeled) / power.sqrt()
            # Retain the absolute residual strength and bound outliers relative to the observed unit RMS.
            innovation = adjoint / rms(adjoint).clamp_min(1.)
            fields = torch.cat((incoming, coarse, pair(current), pair(innovation), noise_trace), dim=1)
            temporal = .20 * anchor_rms * complex_iq(prior(fields))
            spectral_edit = gain(current, local, measured, innovation, anchor_rms[:, None], noise)
            proposal = temporal + spectral_edit
            displacement = current - anchor + solve_edit(action, proposal, solve_power)
            current = anchor + displacement * (EDIT_LIMIT * anchor_rms / rms(displacement)).clamp_max(1.)
            outputs.append(scale * current)
            if stage == 0:
                modeled = action(current)
        return RecoveryResult(scale * spectral, scale * anchor, *outputs, observed, scale, action, variance)

    def restore(self, received):
        return self.refine(self.prepare(received))

    def forward(self, native):
        validate_native_iq(native)
        paired = native.ndim == 3
        restored = self.restore(complex_iq(native) if paired else native).restored
        if not bool(restored.isfinite().all()):
            raise FloatingPointError('Nonfinite standalone relative MAP waveform')
        return pair(restored) if paired else restored
