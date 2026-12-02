"""Constrain a native residual to preserve first-order packet moments."""

import torch
from torch import nn

from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_lora_main.unified_practical_complement_router import quarter_wave
from experiments.pamf_restoration.models import complex_iq, pair


MAX_EDIT = .10
READOUTS = ('equal_dose_original', 'equal_dose_gain_phase', 'moment_preserving')


def real_inner(x, y):
    return (x * y.conj()).real.mean(-1, keepdim=True)


def moments(waves):
    unit = waves / rms(waves)
    pseudo = unit.square().mean(-1)
    envelope = unit.abs().pow(4).mean(-1)
    return torch.stack((pseudo.real, pseudo.imag, envelope), dim=-1)


def match_size(edit, size):
    norm = real_inner(edit, edit).sqrt()
    return edit * (size / norm.clamp_min(1.e-12)).clamp_max(1.)


def constrained_waves(strong, alternate):
    scale = rms(strong)
    unit = strong / scale
    direction = quarter_wave(strong, alternate) - strong
    quadrature = unit.conj()
    axes = (unit, 1j*unit, quadrature, 1j*quadrature, unit*unit.abs().square())
    basis = []
    remaining = direction
    for axis in axes:
        for vector in basis:
            axis = axis - real_inner(axis, vector) * vector
        power = real_inner(axis, axis)
        vector = axis * torch.where(power > 1.e-8, power.clamp_min(1.e-8).rsqrt(), 0.)
        remaining = remaining - real_inner(remaining, vector) * vector
        basis.append(vector)
        if len(basis) == 2:
            gain_phase = remaining
    size = real_inner(remaining, remaining).sqrt().minimum(scale * MAX_EDIT)
    waves = torch.stack([strong + match_size(edit, size) for edit in (direction, gain_phase, remaining)], dim=1)
    original_energy = real_inner(gain_phase, gain_phase)
    removed_fraction = (1. - real_inner(remaining, remaining) / original_energy.clamp_min(1.e-24)).clamp(0., 1.)
    removed_fraction = torch.where(original_energy > 1.e-24, removed_fraction, 0.)
    return waves, removed_fraction.squeeze(-1)


class NativeMomentConstrainedFusion(nn.Module):
    """The same moment-constrained branch fusion on each native IQ layout."""

    def __init__(self, fixed, independent, anchor):
        super().__init__()
        if anchor not in (1, 2):
            raise ValueError('Expected the fixed native strong branch')
        self.fixed = fixed.eval().requires_grad_(False)
        self.independent = independent.eval().requires_grad_(False)
        self.register_buffer('local_reference', torch.tensor(anchor == 1))

    def proposals(self, raw, strong):
        alternate = self.independent.restore(raw).restored
        return constrained_waves(strong, alternate)

    def forward(self, native):
        validate_native_iq(native)
        paired = native.ndim == 3
        raw = complex_iq(native) if paired else native
        branches, valid = self.fixed.accelerated_branches(raw)
        strong = torch.where(self.local_reference, branches.local, branches.posterior)
        waves, _ = self.proposals(raw, strong)
        final = waves[:, -1]
        if not bool(valid & final.isfinite().all()):
            raise FloatingPointError('Invalid native moment-constrained output')
        return pair(final) if paired else final
