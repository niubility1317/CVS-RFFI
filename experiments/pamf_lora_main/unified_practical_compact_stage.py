"""A compact two-stage native prior with an amplitude-preserving fusion readout."""

import torch
from torch import nn

from experiments.pamf_lora_main.unified_envelope_preservation import cap_amplitude
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_practical_two_stage import NativeTwoStageBridge
from experiments.pamf_r38_compression_methods.models import prune_core
from experiments.pamf_reception_restore.models import Core


PRIOR_WIDTHS = (12, 16, 28, 40)


class NativeCompactTwoStageBridge(NativeTwoStageBridge):
    """Compress only the two native prior cores, preserving their receiver context and CG."""

    def __init__(self, backbone, anchor):
        super().__init__(backbone, anchor)
        original = self.physical.priors
        narrow = nn.ModuleList(Core(incoming=9, widths=PRIOR_WIDTHS) for _ in original)
        for source, target in zip(original, narrow, strict=True):
            prune_core(source.cpu(), target)
        self.physical.priors = narrow.to(device=self.physical.scale_exponent.device)


def amplitude_fusion(reference, proposal):
    """Use the proposal magnitude as a bounded gain on the intact reference."""
    magnitude = reference.abs()
    denominator = magnitude.clamp_min(.001 * rms(reference))
    relative = ((proposal.abs() - magnitude) / denominator).clamp(-1., 1.)
    return cap_amplitude(reference, .25 * relative * reference)
