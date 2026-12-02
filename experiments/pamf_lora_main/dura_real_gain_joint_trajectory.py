"""Train the full physical front end and two priors from legal native R17 weights."""

from copy import deepcopy
from typing import NamedTuple

import torch
from torch import nn

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main.dura_real_gain_frequency_mix import FrequencyMix
from experiments.pamf_lora_main.dura_real_gain_stage_trust import packet_features
from experiments.pamf_lora_main.dura_real_gain_unified_spectral_precision import rms
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_restoration.models import complex_iq, pair
from experiments.pamf_uncertainty_restore.models import weighted_map


class References(NamedTuple):
    local: torch.Tensor
    anchor: torch.Tensor
    strength: torch.Tensor
    first_guide: torch.Tensor

    def take(self, indices, device):
        return References(*(values[indices].to(device) for values in self))


def prior_center(prior, received, coarse, current, adjoint, log_variance):
    innovation = pair(adjoint)
    norm = (innovation.square().mean((1, 2), keepdim=True) + 1e-6).sqrt()
    inputs = torch.cat((received, coarse, pair(current), innovation / norm, log_variance), dim=1)
    return complex_iq(coarse + SCALE * prior(inputs))


def frozen_references(source, observation):
    local, scale, observed, coarse, action, variance = observation
    features = packet_features(observed, coarse, local / scale, action, variance)
    score = (features - source.feature_center) @ source.feature_direction
    strength = ((score - source.clean_limit) / source.score_width).clamp(0., 1.)[:, None]
    if source.anchor == 'real_gain':
        return References(local, local, strength, local)

    received = pair(observed)
    log_variance = (variance.log().clamp(-16, 4) / 8.)[:, None, None].expand(-1, 1, observed.shape[-1])
    current = complex_iq(coarse)
    stages = []
    for prior in source.original.physical.priors:
        adjoint = action.adjoint(observed - action(current))
        proposal = prior_center(prior, received, coarse, current, adjoint, log_variance)
        current = weighted_map(action, observed, proposal, variance, steps=2, initial=current)
        stages.append(scale * current)
    return References(local, stages[-1], strength, stages[-2])


class JointTrajectoryDura(nn.Module):
    """Combine both trainable DURA stages with positive, per-bin real-gain mixing."""

    def __init__(self, source):
        super().__init__()
        physical = source.original.physical
        self.source = source.requires_grad_(False).eval()
        self.coarse = deepcopy(physical.coarse).requires_grad_(True)
        self.estimator = deepcopy(physical.estimator).requires_grad_(True)
        self.priors = deepcopy(physical.priors[-2:]).requires_grad_(True)
        self.gain = FrequencyMix()

    @torch.no_grad()
    def references(self, raw):
        return frozen_references(self.source, self.source.observation(raw))

    def context(self, raw):
        physical = self.source.original.physical
        scale = rms(raw).pow(physical.scale_exponent)
        observed = raw / scale
        received = pair(observed)
        coarse = self.coarse(received)
        action, variance = self.estimator(received, coarse, variance_from_minimum=physical.variance_from_minimum)
        return scale, observed, received, coarse, action, variance[:, None]

    def stages(self, context, ref, *, use_gain=True):
        scale, observed, received, coarse, action, variance = context
        log_variance = (variance.log().clamp(-16, 4) / 8.).unsqueeze(-1).expand(-1, 1, observed.shape[-1])
        current = ref.anchor / scale
        local = ref.local / scale
        outputs = []
        for prior in self.priors:
            adjoint = action.adjoint(observed - action(current))
            proposal = prior_center(prior, received, coarse, current, adjoint, log_variance)
            if use_gain:
                proposal, _ = self.gain(observed, proposal, local)
            solved = reused_map(action, proposal, current, variance, adjoint)
            native = scale * solved
            protected = ref.anchor + ref.strength * (native - ref.anchor)
            outputs.append(protected)
            current = protected / scale
        return outputs[0], outputs[1], native

    def observe(self, raw):
        return self.context(raw), self.references(raw)

    def readouts(self, context, ref):
        first, final, unprotected = self.stages(context, ref)
        no_gain = self.stages(context, ref, use_gain=False)[1]
        return first, final, ref.anchor, no_gain, unprotected

    def forward(self, received, *, readout=False):
        paired = received.ndim == 3
        if paired:
            if received.shape[1:] != (2, 256) or received.dtype != torch.float32:
                raise ValueError('Expected native float32 WiSig I/Q [B,2,256]')
            received = complex_iq(received)
        elif received.ndim != 2 or received.shape[1:] != (8192,) or received.dtype != torch.complex64:
            raise ValueError('Expected native complex64 LoRa I/Q [B,8192]')
        if not len(received):
            raise ValueError('Expected a nonempty native packet batch')
        context, ref = self.observe(received)
        if readout:
            result = self.readouts(context, ref)
            return tuple(pair(w) for w in result) if paired else result
        final = self.stages(context, ref)[1]
        return pair(final) if paired else final
