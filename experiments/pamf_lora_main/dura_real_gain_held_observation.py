"""Require restoration support on samples withheld from the two branch forwards."""

import torch
from torch import nn

from experiments.pamf_lora_main.dura_real_gain_unified_spectral_precision import rms
from experiments.pamf_restoration.models import complex_iq, pair


HOLDOUT_PERIOD = 8
HOLDOUT_OFFSETS = (0, 4)
RIDGE = .02
MAX_DOSE = .50
MAX_EDIT = .20
ROUTING = 'held_observation'


def masked_observations(raw):
    positions = torch.arange(raw.shape[-1], device=raw.device) % HOLDOUT_PERIOD
    held = torch.stack(tuple(positions == offset for offset in HOLDOUT_OFFSETS))
    masked = raw.unsqueeze(0).masked_fill(held[:, None], 0.)
    return masked, held


def supported_dose(residual, direction, held):
    mask = held[:, None]
    correlation = ((residual.conj() * direction).real * mask).sum(-1)
    energy = (direction.abs().square() * mask).sum(-1)
    residual_power = (residual.abs().square() * mask).sum(-1)
    slope = correlation / (energy + RIDGE * residual_power).clamp_min(1e-12)
    return slope.clamp(0., MAX_DOSE).amin(0)


def positive_agreement(delta, masked_delta):
    alignment = (delta.conj() * masked_delta).real.sum(-1)
    energy = delta.norm(dim=-1) * masked_delta.norm(dim=-1)
    return (alignment / energy.clamp_min(1e-12)).clamp(0., 1.).amin(0)


class HeldObservationFusion(nn.Module):
    """Keep an unchanged source anchor when held observations disagree on the edit."""

    def __init__(self, original, anchor):
        super().__init__()
        if anchor not in ('real_gain', 'posterior'):
            raise ValueError('Expected a registered source anchor')
        self.original = original.requires_grad_(False)
        self.anchor = anchor
        self.register_buffer('clean_limit', torch.zeros(()))

    def branches(self, raw):
        local = self.original.packet(raw)[0]
        posterior = self.original.physical(raw)[0]
        return local, posterior

    def ordered(self, local, posterior):
        return (local, posterior) if self.anchor == 'real_gain' else (posterior, local)

    def anchor_only(self, raw):
        branch = self.original.packet if self.anchor == 'real_gain' else self.original.physical
        return branch(raw)[0]

    @staticmethod
    def anchor_edit(raw, anchor):
        return (anchor - raw).norm(dim=-1) / raw.norm(dim=-1).clamp_min(1e-8)

    def held_components(self, raw):
        masked, held = masked_observations(raw)
        flat = masked.flatten(0, 1)
        anchor, donor = self.ordered(*self.branches(flat))
        physical = self.original.physical
        scale = rms(flat).pow(physical.scale_exponent)
        received = pair(flat / scale)
        coarse = physical.coarse(received)
        action, _ = physical.estimator(received, coarse, variance_from_minimum=physical.variance_from_minimum)
        difference = donor - anchor
        restored = action(anchor / scale).reshape_as(masked)
        direction = action(difference / scale).reshape_as(masked)
        residual = raw[None] / scale.reshape(*masked.shape[:2], 1) - restored
        return supported_dose(residual, direction, held), difference.reshape_as(masked)

    def recover(self, raw):
        local, posterior = self.branches(raw)
        anchor, donor = self.ordered(local, posterior)
        active = (self.anchor_edit(raw, anchor) > self.clean_limit).nonzero().flatten()
        dose = raw.real.new_zeros(len(raw))
        if not len(active):
            return anchor, local, posterior, dose
        selected_anchor = anchor.index_select(0, active)
        delta = donor.index_select(0, active) - selected_anchor
        evidence, held_delta = self.held_components(raw.index_select(0, active))
        agreement = positive_agreement(delta, held_delta)
        cap = MAX_EDIT * selected_anchor.norm(dim=-1) / delta.norm(dim=-1).clamp_min(1e-8)
        applied = (evidence * agreement).minimum(cap)
        update = selected_anchor + applied[:, None] * delta
        restored = anchor.index_copy(0, active, update)
        return restored, local, posterior, dose.index_copy(0, active, applied)

    def forward(self, received, *, return_parts=False, routing=ROUTING):
        paired = received.ndim == 3
        if paired:
            if received.shape[1:] != (2, 256) or received.dtype != torch.float32:
                raise ValueError('Expected native float32 WiSig I/Q [B,2,256]')
            received = complex_iq(received)
        elif received.ndim != 2 or received.shape[1:] != (8192,) or received.dtype != torch.complex64:
            raise ValueError('Expected native complex64 LoRa I/Q [B,8192]')
        if routing != ROUTING or not len(received):
            raise ValueError('Expected a nonempty native held-observation input')
        result, local, posterior, dose = self.recover(received)
        values = (result, local, posterior)
        if paired:
            values = tuple(pair(value) for value in values)
        return (*values, dose) if return_parts else values[0]
