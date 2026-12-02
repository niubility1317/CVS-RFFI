"""Probe receiver-gain stability of the two complete native restoration paths."""

from typing import NamedTuple

import torch
from torch import nn

from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_restoration.models import complex_iq, pair


GAIN = 2.
STRENGTH = .5
LIMIT = .05
GROUPS = 8


def bounded(reference, delta):
    """Cap the edit in the original packet coordinates."""
    return delta * (LIMIT * rms(reference) / rms(delta)).clamp_max(1.)


def agreement(reference_update, other_update):
    """Keep the reference direction where the two paths support it."""
    first, second = (x.unflatten(-1, (GROUPS, -1)) for x in (reference_update, other_update))
    relative = (first * second.conj()).mean(-1, keepdim=True).real
    cosine = (relative / (rms(first) * rms(second))).clamp(0., 1.)
    return (first * cosine).flatten(-2)


def orbit(raw):
    """Produce reciprocal gain views, both on the unchanged native grid."""
    return torch.cat((raw * GAIN, raw / GAIN))


def gain_delta(reference, changed):
    higher, lower = changed.chunk(2)
    higher, lower = higher / GAIN, lower * GAIN
    return higher, lower, .5 * (higher + lower) - reference


class OrbitReadouts(NamedTuple):
    reference: torch.Tensor
    other: torch.Tensor
    gain_up: torch.Tensor
    gain_down: torch.Tensor
    coarse_average: torch.Tensor | None
    output_average: torch.Tensor
    branch_agreement: torch.Tensor
    valid: torch.Tensor


class NativeGainOrbit(nn.Module):
    """A shared gain-stability correction over the intact packet and MAP paths."""

    def __init__(self, backbone, anchor):
        super().__init__()
        if anchor not in (1, 2):
            raise ValueError('Expected a source-selected complete native reference')
        self.model = backbone.eval().requires_grad_(False)
        self.register_buffer('posterior_reference', torch.tensor(anchor == 2))

    def _select(self, local, posterior):
        return torch.where(self.posterior_reference, posterior, local)

    def readouts(self, raw, *, include_coarse=True):
        alternate_gain = orbit(raw)
        packet, physical = self.model.packet, self.model.physical
        nominal_packet = packet.prepare_coarse(raw, static_band=True)
        nominal_posterior = physical.prepare_coarse(raw)
        gain_packet = packet.prepare_coarse(alternate_gain, static_band=True)
        gain_posterior = physical.prepare_coarse(alternate_gain)

        local = packet.finish_coarse(nominal_packet, static_band=True)
        local_gain = packet.finish_coarse(gain_packet, static_band=True)
        posterior, _, nominal_valid = physical.solve_prepared(nominal_posterior, reuse_innovation=True)
        posterior_gain, _, gain_valid = physical.solve_prepared(gain_posterior, reuse_innovation=True)
        reference = self._select(local, posterior)
        other = self._select(posterior, local)
        higher, lower, local_delta = gain_delta(local, local_gain)
        higher_posterior, lower_posterior, posterior_delta = gain_delta(posterior, posterior_gain)
        delta = self._select(local_delta, posterior_delta)
        other_delta = self._select(posterior_delta, local_delta)
        output_average = reference + bounded(reference, STRENGTH * delta)
        branch_agreement = reference + bounded(reference, STRENGTH * agreement(delta, other_delta))
        valid = nominal_valid & gain_valid
        waves = (reference, other, self._select(higher, higher_posterior), self._select(lower, lower_posterior))
        valid = valid & torch.stack([torch.isfinite(wave).all() for wave in
                                    (*waves, local_gain, posterior_gain, output_average, branch_agreement)]).all()

        coarse_average = None
        if include_coarse:
            coarse_local = nominal_packet.waveform * nominal_packet.packet_scale
            perturbed_local = gain_packet.waveform * gain_packet.packet_scale
            coarse_posterior = complex_iq(nominal_posterior.coarse) * nominal_posterior.scale
            perturbed_posterior = complex_iq(gain_posterior.coarse) * gain_posterior.scale
            _, _, local_step = gain_delta(coarse_local, perturbed_local)
            _, _, posterior_step = gain_delta(coarse_posterior, perturbed_posterior)
            adjusted_local = packet.finish_coarse(
                nominal_packet, static_band=True, adjustment=bounded(coarse_local, STRENGTH * local_step))
            adjusted_posterior, _, adjusted_valid = physical.solve_prepared(
                nominal_posterior, reuse_innovation=True,
                adjustment=bounded(coarse_posterior, STRENGTH * posterior_step))
            coarse_average = self._select(adjusted_local, adjusted_posterior)
            valid = valid & adjusted_valid & torch.isfinite(adjusted_local).all() & torch.isfinite(coarse_average).all()

        return OrbitReadouts(*waves, coarse_average, output_average, branch_agreement, valid)

    def forward(self, received):
        validate_native_iq(received)
        paired = received.ndim == 3
        result = self.readouts(complex_iq(received) if paired else received, include_coarse=False)
        if not bool(result.valid):
            raise FloatingPointError('Nonfinite native gain-stability correction')
        return pair(result.branch_agreement) if paired else result.branch_agreement
