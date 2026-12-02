"""Fuse both complete native recovery branches on one shared time-frequency graph."""

from typing import NamedTuple

import torch
from torch import nn

from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_restoration.models import complex_iq, pair, zero_output


class FusionInput(NamedTuple):
    received: torch.Tensor
    reference: torch.Tensor
    alternate: torch.Tensor


class ComplexResidualMixer(nn.Module):
    def __init__(self, *, spectral, alternate_direction=True):
        super().__init__()
        padding = 'circular' if spectral else 'zeros'
        self.local = nn.Sequential(
            nn.Conv1d(10, 32, 7, padding=3, padding_mode=padding), nn.SiLU(),
            nn.Conv1d(32, 32, 7, padding=9, dilation=3, padding_mode=padding), nn.SiLU(),
            nn.Conv1d(32, 32, 7, padding=12, dilation=4, padding_mode=padding), nn.SiLU(),
        )
        self.alternate_direction = alternate_direction
        self.combine = zero_output(nn.Conv1d(64, 6 if alternate_direction else 4, 1))

    @staticmethod
    def correlation(left, right):
        power = (1. + left.abs().square()) * (1. + right.abs().square())
        return left * right.conj() / power.sqrt()

    def forward(self, current, anchor, observed_residual, alternate_features, alternate_basis):
        observed_agreement = self.correlation(current, observed_residual)
        other_agreement = self.correlation(current, alternate_features)
        magnitudes = tuple(x.abs().log1p() for x in (current, anchor, observed_residual, alternate_features, current-anchor))
        shared = magnitudes[2].mean(1, keepdim=True).expand_as(current.real)
        inputs = torch.stack((*magnitudes, observed_agreement.real, observed_agreement.imag,
                              other_agreement.real, other_agreement.imag, shared), 2)
        local = self.local(inputs.clamp(-8., 8.).flatten(0, 1))
        context = local.mean(-1, keepdim=True).expand_as(local)
        coefficients = (.25 * self.combine(torch.cat((local, context), 1)).tanh()).unflatten(0, current.shape[:2])
        real, imag = coefficients.chunk(2, dim=2)
        directions = (current, observed_residual, alternate_basis) if self.alternate_direction else (current, observed_residual)
        basis = torch.stack(directions, 2)
        return (torch.complex(real, imag) * basis).sum(2)


class DualExchange(nn.Module):
    """Use a coherent alternate residual, followed by a time-domain refinement."""

    GROUPS = 8
    SPECTRAL_LIMIT = .20
    TOTAL_LIMIT = .30

    def __init__(self, *, alternate_direction=True):
        super().__init__()
        self.spectral = ComplexResidualMixer(spectral=True, alternate_direction=alternate_direction)
        self.temporal = ComplexResidualMixer(spectral=False, alternate_direction=alternate_direction)

    @staticmethod
    def project(values, basis):
        coefficient = (values * basis.conj()).mean(-1, keepdim=True)
        return basis * (coefficient / basis.abs().square().mean(-1, keepdim=True).clamp_min(1.e-6))

    @staticmethod
    def limited(update, limit):
        return update * (limit / rms(update.flatten(1))).clamp_max(1.)[:, :, None]

    def forward(self, received, reference, alternate, *, use_features=True, use_direction=True):
        scale = rms(reference)
        raw, anchor, other = ((x / scale).unflatten(-1, (self.GROUPS, -1)) for x in (received, reference, alternate))
        aligned = self.project(anchor, other)
        side_residual = aligned - self.project(aligned, anchor)
        data_residual = raw - anchor
        anchor_f, observed_f, other_f = (torch.fft.fft(x, norm='ortho') for x in (anchor, data_residual, side_residual))
        features_f = other_f if use_features else torch.zeros_like(other_f)
        basis_f = other_f if use_direction else torch.zeros_like(other_f)
        first = torch.fft.ifft(self.spectral(anchor_f, anchor_f, observed_f, features_f, basis_f), norm='ortho')
        first = self.limited(first, self.SPECTRAL_LIMIT)
        features = side_residual if use_features else torch.zeros_like(side_residual)
        basis = side_residual if use_direction else torch.zeros_like(side_residual)
        second = self.temporal(anchor + first, anchor, data_residual, features, basis)
        update = self.limited(first + second, self.TOTAL_LIMIT)
        return reference + scale * update.flatten(1)


class PracticalDualExchange(nn.Module):
    """Both native layouts run both experts and the same trainable fusion stages."""

    def __init__(self, model, anchor, *, alternate_direction=True):
        super().__init__()
        if anchor not in (1, 2):
            raise ValueError('Expected a source-selected complete reference branch')
        self.model = model
        self.fusion = DualExchange(alternate_direction=alternate_direction)
        self.register_buffer('posterior_reference', torch.tensor(anchor == 2))

    def prepare(self, raw):
        both, valid = self.model.accelerated_branches(raw)
        reference = torch.where(self.posterior_reference, both.posterior, both.local)
        alternate = torch.where(self.posterior_reference, both.local, both.posterior)
        return FusionInput(raw, reference, alternate), valid

    def native_references(self, received):
        raw = complex_iq(received) if received.ndim == 3 else received
        inputs, valid = self.prepare(raw)
        return inputs.reference, inputs.alternate, valid

    def readouts(self, raw):
        frame, valid = self.prepare(raw)
        fused = self.fusion(*frame)
        single = self.fusion(raw, frame.reference, torch.zeros_like(frame.alternate))
        return frame.reference, single, fused, valid & torch.isfinite(fused).all() & torch.isfinite(single).all()

    def forward(self, received):
        validate_native_iq(received)
        paired = received.ndim == 3
        frame, valid = self.prepare(complex_iq(received) if paired else received)
        fused = self.fusion(*frame)
        if not bool(valid & torch.isfinite(fused).all()):
            raise FloatingPointError('Nonfinite shared native dual-branch fusion')
        return pair(fused) if paired else fused
