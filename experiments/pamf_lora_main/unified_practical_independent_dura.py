"""Native, observation-only two-stage restoration with a positive spectral prior."""

from typing import NamedTuple

import torch
from torch import nn

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main.shared_scratch_model import PacketActionEstimator
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_lora_main.unified_practical_two_stage import SpectralPriorGuide
from experiments.pamf_r46_cuda_graph.program import StaticAction
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_reception_restore.models import ComplexTFUNet, Core
from experiments.pamf_restoration.models import complex_iq, pair, zero_output


WIDTHS = (16, 32, 48, 64)


class CompactTimeFrequencyCoarse(ComplexTFUNet):
    def __init__(self, widths=WIDTHS):
        nn.Module.__init__(self)
        self.spectral = Core(incoming=4, outgoing=4, widths=widths)
        self.temporal = Core(incoming=4, widths=widths)

    def forward(self, received):
        spectral = self.spectral_observation(received)
        return received + self.temporal(torch.cat((received, spectral), dim=1)), spectral


class CompactPacketAction(PacketActionEstimator):
    def __init__(self):
        nn.Module.__init__(self)
        self.core = Core(incoming=4, outgoing=4, widths=WIDTHS)
        self.global_head = zero_output(nn.Linear(WIDTHS[-1], 129))
        impulse = torch.zeros(64)
        impulse[0] = 1.
        self.register_buffer('initial_kernel', impulse)


class RecoveryResult(NamedTuple):
    spectral: torch.Tensor
    coarse: torch.Tensor
    first: torch.Tensor
    restored: torch.Tensor
    observed: torch.Tensor
    scale: torch.Tensor
    action: StaticAction
    variance: torch.Tensor


class NativeIndependentDura(nn.Module):
    """The same full restoration graph is fitted independently for each native grid."""

    def __init__(self):
        super().__init__()
        self.coarse = CompactTimeFrequencyCoarse()
        self.estimator = CompactPacketAction()
        self.priors = nn.ModuleList(Core(incoming=9, widths=WIDTHS) for _ in range(2))
        self.gain = SpectralPriorGuide()

    def restore(self, received):
        scale = rms(received)
        observed = received / scale
        incoming = pair(observed)
        coarse, spectral = self.coarse(incoming)
        action, variance = self.estimator(incoming, coarse, action_factory=StaticAction)
        power = ((action.main.abs().square() + action.image.abs().square()).mean(-1, keepdim=True)
                 * action.kernel.abs().square().sum(-1, keepdim=True)).clamp_min(1.e-5)
        relative_noise = (variance[:, None] / power).log().clamp(-16., 4.)[:, :, None] / 8.
        log_noise = relative_noise.expand(-1, 1, observed.shape[-1])
        adjusted_variance = variance[:, None] + .002 * power
        coarse_iq = complex_iq(coarse)
        scale_coarse = rms(coarse_iq)[:, None]
        guide = self.gain.spectrum(complex_iq(spectral))
        measured = self.gain.spectrum(observed)
        current = coarse_iq
        waveform = []
        for prior in self.priors:
            adjoint = action.adjoint(observed - action(current))
            innovation = pair(adjoint / rms(adjoint).clamp_min(.01))
            proposal = complex_iq(coarse + SCALE * prior(
                torch.cat((incoming, coarse, pair(current), innovation, log_noise), dim=1)))
            proposal = proposal + self.gain(proposal, guide, measured, adjoint, scale_coarse, relative_noise)
            # Starting from the proposal preserves the prior gradient at the identity initialization.
            residual = action.adjoint(observed - action(proposal))
            current = reused_map(action, proposal, proposal, adjusted_variance, residual)
            waveform.append(scale * current)
        return RecoveryResult(scale * complex_iq(spectral), scale * coarse_iq, *waveform,
                              observed, scale, action, adjusted_variance)

    def forward(self, native):
        validate_native_iq(native)
        paired = native.ndim == 3
        raw = complex_iq(native) if paired else native
        restored = self.restore(raw).restored
        if not bool(restored.isfinite().all()):
            raise FloatingPointError('Nonfinite independent native restoration')
        return pair(restored) if paired else restored
