"""Combine the original real-gain and MAP priors before the selected native solve."""

from typing import NamedTuple

import torch
from torch import nn

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main.unified_inherited_fusion import Measurement, PacketCoarse, PosteriorCoarse, rms
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_lora_main.unified_stage_precision import (
    LocalObservationPrecision, WINDOW, map_step, precision_features, prior_state,
)
from experiments.pamf_restoration.models import complex_iq, pair


RMS_LIMIT = .08


class FirstPriorState(NamedTuple):
    local: PacketCoarse
    posterior: PosteriorCoarse
    measurement: Measurement
    current: torch.Tensor
    first: tuple
    log_variance: torch.Tensor


def mean_power(value):
    return value.abs().square().mean(-1, keepdim=True)


def complementary_prior(primary, alternate):
    """Keep the primary global complex scale and retain only the alternate shape."""
    primary_power = mean_power(primary).clamp_min(1.e-8)
    alternate_power = mean_power(alternate).clamp_min(1.e-8)
    cross = (primary * alternate.conj()).mean(-1, keepdim=True)
    aligned = alternate * (cross / alternate_power)
    parallel = (primary.conj() * aligned).mean(-1, keepdim=True) / primary_power
    direction = aligned - primary * parallel
    return torch.where(mean_power(direction) > 1.e-8*primary_power, direction, 0.)


def supported_shift(direction, measured_direction, residual, sigma, primary, weight):
    signal_cost = (weight * measured_direction.abs().square()).mean(-1, keepdim=True)
    prior_cost = sigma[:, None] / SCALE**2 * mean_power(direction)
    numerator = (weight * (measured_direction.conj() * residual).real).mean(-1, keepdim=True)
    amount = (numerator / (signal_cost + prior_cost).clamp_min(1.e-12)).clamp(0., 1.)
    amount = torch.minimum(amount, RMS_LIMIT * rms(primary) / rms(direction))
    return direction*amount


class NativeFirstPriorFusion(nn.Module):
    """Use the same measured support rule in either source-selected prior coordinate."""

    def __init__(self, backbone, anchor):
        super().__init__()
        if anchor not in (1,2) or len(backbone.physical.priors) != 3:
            raise ValueError('Expected the lawful complete native recovery branches')
        self.backbone = backbone.eval().requires_grad_(False)
        self.anchor = anchor
        self.precision = LocalObservationPrecision()

    def prepare(self, raw):
        local = self.backbone.packet.prepare_coarse(raw,static_band=True)
        physics = self.backbone.physical
        posterior = physics.prepare_coarse(raw)
        measurement = physics.measure(posterior,reuse_innovation=True)
        current = complex_iq(posterior.coarse)
        log_variance = measurement.sigma[:,None,None].log().clamp(-16,4).expand(-1,1,current.shape[-1])/8
        first = prior_state(physics.priors[0],posterior,measurement,current,log_variance)
        return FirstPriorState(local,posterior,measurement,current,first,log_variance)

    def selected_prior(self, state):
        local = state.local.waveform * state.local.packet_scale / state.posterior.scale
        posterior = state.first[0]
        return (local,posterior) if self.anchor==1 else (posterior,local)

    def proposals(self, state, local_full):
        primary, alternate = self.selected_prior(state)
        direction = complementary_prior(primary,alternate)
        action = state.measurement.action
        projection = action(direction)
        residual = state.measurement.normalized - action(primary)
        weights = self.precision(precision_features(state.posterior,state.measurement,local_full))
        local_weight = weights.repeat_interleave(WINDOW,dim=-1)
        return tuple(supported_shift(direction,projection,residual,state.measurement.sigma,primary,weight)
                     for weight in (torch.ones_like(local_weight[:,:1]),local_weight))

    def restore(self, state, adjustment=None):
        if self.anchor==1:
            delta = adjustment * state.posterior.scale if adjustment is not None else None
            return self.backbone.packet.finish_coarse(state.local,static_band=True,adjustment=delta)
        proposal, innovation, residual = state.first
        if adjustment is not None:
            proposal = proposal + adjustment
        current = map_step(state.measurement,state.current,(proposal,innovation,residual))
        for prior in self.backbone.physical.priors[1:]:
            mapped = prior_state(prior,state.posterior,state.measurement,current,state.log_variance)
            current = map_step(state.measurement,current,mapped)
        return current * state.posterior.scale

    def readouts(self, state, local_full):
        shifts = self.proposals(state,local_full)
        outputs = tuple(self.restore(state,delta) for delta in shifts)
        valid = torch.stack([wave.isfinite().all() for wave in (*outputs,*shifts,state.measurement.sigma)]).all()
        return (*outputs,valid & (state.measurement.sigma > 0).all())

    def cached_readouts(self, raw, reference, alternate):
        local_full = reference if self.anchor==1 else alternate
        return self.readouts(self.prepare(raw),local_full)

    def forward(self, received):
        validate_native_iq(received)
        paired = received.ndim==3
        raw = complex_iq(received) if paired else received
        state = self.prepare(raw)
        local = self.backbone.packet.finish_coarse(state.local,static_band=True)
        _, weighted, valid = self.readouts(state,local)
        if not bool(valid):
            raise FloatingPointError('Invalid native first-prior fusion')
        return pair(weighted) if paired else weighted
