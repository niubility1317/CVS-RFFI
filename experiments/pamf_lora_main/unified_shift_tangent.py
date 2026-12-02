"""Keep the part of a shift proposal orthogonal to simple anchor changes."""

import torch
from torch.nn import functional as F

from experiments.pamf_lora_main.unified_final_residual_fusion import cap_output
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_shift_consensus import NativeShiftConsensus, OFFSET


SEGMENTS = 8


def real_inner(left, right):
    return (left * right.conj()).real.mean(-1, keepdim=True)


def orthogonal_remainder(edit, directions):
    """Project away a small real-linear span, including degenerate signal blocks."""
    basis = []
    for direction in directions:
        for previous in basis:
            direction = direction - real_inner(direction, previous) * previous
        squared = real_inner(direction, direction)
        unit = torch.where(squared > 1.e-12, direction / squared.clamp_min(1.e-12).sqrt(), 0.)
        basis.append(unit)
        edit = edit - real_inner(edit, unit) * unit
    return edit


def project_blocks(edit, anchor, delay, support, width):
    shape = (-1, width)
    residual, amplitude, timing, active = (
        value.unflatten(-1, shape) for value in (edit, anchor, delay, support)
    )
    time = (torch.arange(width, device=anchor.device, dtype=anchor.real.dtype) + .5) / width - .5
    amplitude = amplitude * active
    phase = 1j * amplitude
    return orthogonal_remainder(residual, (amplitude, phase, time * phase, timing * active)).flatten(-2)


def projected_readouts(reference, proposal):
    scale = rms(reference)
    anchor = reference / scale
    edit = (proposal - reference) / scale
    width = anchor.shape[-1]
    index = torch.arange(width, device=anchor.device)
    support = ((index >= OFFSET) & (index < width - OFFSET)).expand_as(anchor.real).to(anchor.real.dtype)
    left = torch.cat((anchor[:, :1], anchor[:, :-1]), dim=-1)
    right = torch.cat((anchor[:, 1:], anchor[:, -1:]), dim=-1)
    delay = .5 * (right - left)
    arguments = (edit, anchor, delay, support)
    whole = project_blocks(*arguments, width)
    size = width // SEGMENTS
    hop = size // 2
    direct = project_blocks(*arguments, size)
    staggered = project_blocks(*(F.pad(value, (hop, hop)) for value in arguments), size)
    weight = (torch.pi * (index.remainder(size).to(anchor.real.dtype) + .5) / size).sin().square()
    local = weight * direct + (1. - weight) * staggered[:, hop:-hop]
    return cap_output(reference, scale, whole), cap_output(reference, scale, local)


class NativeProjectedShift(NativeShiftConsensus):
    """Apply whole-packet and overlapping local projections to the same proposals."""

    def cached_readouts(self, received, reference, alternate):
        proposal, _, valid = super().cached_readouts(received, reference, alternate)
        whole, local = projected_readouts(reference, proposal)
        return whole, local, valid & whole.isfinite().all() & local.isfinite().all()
