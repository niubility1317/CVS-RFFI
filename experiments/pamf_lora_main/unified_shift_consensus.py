"""Restore symmetric sample-grid offsets and fuse their aligned IQ proposals."""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_lora_main.unified_final_residual_fusion import block_mean, cap_output
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_lora_main.unified_observable_repair import align_unit
from experiments.pamf_lora_main.unified_practical_stage_tuning import PracticalStageTunedRecovery
from experiments.pamf_restoration.models import complex_iq, pair


OFFSET = 3
EDGE_TAPER = 12


def symmetric_shift(raw):
    left = torch.cat((raw[:, OFFSET:], raw[:, -1:].expand(-1, OFFSET)), dim=-1)
    right = torch.cat((raw[:, :1].expand(-1, OFFSET), raw[:, :-OFFSET]), dim=-1)
    return torch.cat((left, right))


def undo_shift(values, reference):
    left, right = values.chunk(2)
    return (torch.cat((reference[:, :OFFSET], left[:, :-OFFSET]), dim=-1),
            torch.cat((right[:, OFFSET:], reference[:, -OFFSET:]), dim=-1))


def expand_blocks(weight, width):
    return F.interpolate(weight[:, None], size=width, mode='linear', align_corners=False).squeeze(1)


def restore_consensus(reference, alternate, shifted):
    scale = rms(reference)
    anchor = reference / scale
    left, right = (align_unit(value, anchor) for value in undo_shift(shifted, reference))
    midpoint = .5 * (left + right) - anchor
    disagreement = .5 * (left - right)
    evidence = align_unit(alternate, anchor) - anchor - midpoint
    support = block_mean(midpoint.abs().square())
    uncertainty = block_mean(disagreement.abs().square())
    evidence_power = block_mean(evidence.abs().square())
    reliability = support / (support + uncertainty + 1.e-6)
    # The alternate branch chooses a point between the two shifted readouts.
    # Large unrelated alternate-branch energy reduces its weight.
    agreement = block_mean((evidence * disagreement.conj()).real)
    position = (agreement / (uncertainty + .25 * evidence_power + 1.e-6)).clamp(-1., 1.)
    width = anchor.shape[-1]
    index = torch.arange(width, device=anchor.device)
    edge = torch.minimum(index, width - 1 - index)
    taper = ((edge - OFFSET + 1) / EDGE_TAPER).clamp(0., 1.)
    weight = .5 * expand_blocks(reliability, width) * taper
    mean_delta = weight * midpoint
    guided_delta = weight * (midpoint + expand_blocks(position, width) * disagreement)
    return cap_output(reference, scale, mean_delta), cap_output(reference, scale, guided_delta)


class NativeShiftConsensus(nn.Module):
    """Use the alternate recovery only to arbitrate sample-grid disagreement."""

    def __init__(self, backbone, anchor):
        super().__init__()
        self.strong = PracticalStageTunedRecovery(backbone, anchor).eval().requires_grad_(False)

    def cached_readouts(self, received, reference, alternate):
        shifted, valid = self.strong.selected(symmetric_shift(received))
        mean, guided = restore_consensus(reference, alternate, shifted)
        return mean, guided, valid & mean.isfinite().all() & guided.isfinite().all()

    def forward(self, received):
        validate_native_iq(received)
        paired = received.ndim == 3
        raw = complex_iq(received) if paired else received
        branches, valid = self.strong.model.accelerated_branches(raw)
        posterior = self.strong.posterior_reference
        reference = torch.where(posterior, branches.posterior, branches.local)
        alternate = torch.where(posterior, branches.local, branches.posterior)
        _, restored, okay = self.cached_readouts(raw, reference, alternate)
        if not bool(valid & okay):
            raise FloatingPointError('Invalid native sample-grid consensus')
        return pair(restored) if paired else restored
