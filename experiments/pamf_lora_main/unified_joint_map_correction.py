"""Refine the complete native reference in a two-direction MAP subspace."""

import torch
from torch import nn

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_measurement_fusion import aligned_innovation
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_restoration.models import complex_iq, pair


MAX_RMS_EDIT = .08


def inner(left, right):
    return (left.conj() * right).real.mean(-1, keepdim=True)


def restrict(reference, edit):
    return edit * (MAX_RMS_EDIT * rms(reference) / rms(edit)).clamp_max(1.)


def normalized_direction(value, reference_scale):
    power = inner(value, value)
    floor = (1.e-4 * reference_scale).clamp_min(1.e-8).square()
    return torch.where(power > floor, value * power.clamp_min(floor).rsqrt(), 0.)


def solve_correction(measurement, reference, alternate):
    """Minimize the same locally weighted quadratic with one or two directions."""
    anchor = reference / measurement.scale
    action = measurement.action
    residual = measurement.normalized - action(anchor)
    sigma = measurement.sigma[:, None]
    observation_weight = (1. + residual.abs().square() /
        (sigma + .25 * inner(residual, residual)).clamp_min(1.e-8)).rsqrt()
    adjoint = action.adjoint(observation_weight * residual)
    anchor_scale = rms(anchor)
    primary = normalized_direction(adjoint, anchor_scale)
    candidate, coherence, _ = aligned_innovation(anchor, alternate / measurement.scale)
    orthogonal = candidate - primary * (inner(primary, candidate) / inner(primary, primary).clamp_min(1.e-8))
    secondary = normalized_direction(orthogonal, torch.maximum(anchor_scale, rms(candidate)))

    first, second = action(primary), action(secondary)
    precision = sigma / SCALE**2
    norm_first = inner(first, observation_weight * first) + precision * inner(primary, primary) + 1.e-6
    norm_second = inner(second, observation_weight * second) + (
        precision * inner(secondary, secondary) / (.10 + .90 * coherence)) + 1.e-6
    cross = inner(first, observation_weight * second) + precision * inner(primary, secondary)
    rhs_first = inner(first, observation_weight * residual)
    rhs_second = inner(second, observation_weight * residual)
    only = rhs_first / norm_first
    slope = cross / norm_first
    extra = (rhs_second - slope * rhs_first) / (norm_second - slope * cross).clamp_min(1.e-6)
    joint = (only - slope * extra) * primary + extra * secondary
    offsets = (restrict(anchor, only * primary), restrict(anchor, joint))
    return tuple(reference + delta * measurement.scale for delta in offsets)


class NativeJointMapCorrection(nn.Module):
    """Keep the common native bases and use the frozen observation action once."""

    def __init__(self, backbone, anchor):
        super().__init__()
        if anchor not in (1, 2):
            raise ValueError('Expected a lawful native source reference')
        self.backbone = backbone.eval().requires_grad_(False)
        self.register_buffer('physical_reference', torch.tensor(anchor == 2))

    def readouts(self, received, reference, alternate):
        physics = self.backbone.physical
        frame = physics.prepare_coarse(received)
        measurement = physics.measure(frame, reuse_innovation=True)
        return solve_correction(measurement, reference, alternate)

    def native_pair(self, received):
        raw = complex_iq(received) if received.ndim == 3 else received
        local, _ = self.backbone.packet(raw, static_band=True)
        posterior, measurement, valid = self.backbone.physical.solve(raw, reuse_innovation=True)
        reference = torch.where(self.physical_reference, posterior, local)
        alternate = torch.where(self.physical_reference, local, posterior)
        returned = solve_correction(measurement, reference, alternate)
        return reference, alternate, returned, valid

    def forward(self, received):
        validate_native_iq(received)
        _, _, (_, fused), valid = self.native_pair(received)
        if not bool(valid & fused.isfinite().all()):
            raise FloatingPointError('Invalid native MAP correction')
        return pair(fused) if received.ndim == 3 else fused
