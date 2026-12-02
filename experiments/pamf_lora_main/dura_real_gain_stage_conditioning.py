"""Use packet real gain to condition every DURA prior and physical update."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main.dura_real_gain_unified_spectral_precision import rms
from experiments.pamf_restoration.models import complex_iq, pair, zero_output
from experiments.pamf_uncertainty_restore.models import weighted_map


ANCHOR_EDIT_LIMIT = .20
BANDS = 32
ROUTING = 'stage_conditioned'


class StageReadout(NamedTuple):
    signals: tuple
    scale: torch.Tensor
    observed: torch.Tensor
    coarse: torch.Tensor
    action: object
    variance: torch.Tensor


class StageConditionedRecovery(nn.Module):
    """Tie a real-gain conditioner across the three inherited R17 stages."""

    def __init__(self, original, anchor):
        super().__init__()
        if anchor not in ('real_gain', 'posterior'):
            raise ValueError('Expected a registered source anchor')
        self.original = original.requires_grad_(False)
        self.anchor = anchor
        self.conditioner = nn.Sequential(
            nn.Conv1d(7, 48, 5, padding=2, padding_mode='circular'),
            nn.SiLU(),
            nn.Conv1d(48, 48, 3, padding=1, padding_mode='circular'),
            nn.SiLU(),
            zero_output(nn.Conv1d(48, 4, 1)),
        )

    def condition(self, current, local, innovation, noise, fraction, trust):
        normalized = innovation * (rms(current) / rms(innovation))
        spectra = torch.fft.fft(torch.stack((current, local - current, normalized), dim=1), norm='ortho')
        stride = current.shape[-1] // BANDS
        power = F.avg_pool1d(spectra.abs().square(), stride)
        relative = (power / power[:, :1].mean(-1, keepdim=True).clamp_min(1e-12)).log1p()
        cross = F.avg_pool1d((spectra[:, :1].conj() * spectra[:, 1:]).real, stride)
        energy = (power[:, :1] * power[:, 1:]).clamp_min(1e-24).sqrt()
        alignment = (cross / energy).clamp(-1., 1.)
        meta = torch.stack((noise, torch.full_like(noise, fraction)), dim=1)
        controls = self.conditioner(torch.cat((relative, alignment, meta[..., None].expand(-1, -1, BANDS)), dim=1))
        controls = trust * controls
        gains = .25 * F.interpolate(controls[:, :3], size=current.shape[-1], mode='linear',
                                    align_corners=False).tanh()
        edit = torch.fft.ifft((gains * spectra).sum(1), norm='ortho')
        relaxation = .40 * controls[:, 3].mean(-1, keepdim=True).tanh()
        return current + edit, relaxation

    def observation(self, raw):
        local, _ = self.original.packet(raw)
        physical = self.original.physical
        scale = rms(raw).pow(physical.scale_exponent)
        observed = raw / scale
        received = pair(observed)
        coarse = physical.coarse(received)
        action, sigma = physical.estimator(received, coarse, variance_from_minimum=physical.variance_from_minimum)
        return local, scale, observed, coarse, action, sigma

    def observation_trust(self, observed, coarse, local, action, sigma):
        return 1.

    def observation_action(self, observed, coarse, local, action, sigma, trust):
        return action

    def terminal_proposal(self, proposal, prior_input, prior_delta, context, adjoint, trust):
        return proposal

    def recover(self, raw, *, trace=False, readout=False):
        local, scale, observed, coarse, action, sigma = self.observation(raw)
        physical = self.original.physical
        received = pair(observed)
        variance = sigma[:, None].expand_as(observed.real)
        noise = variance.log().clamp(-16, 4)[:, None] / 8
        native_local = local / scale
        trust = self.observation_trust(observed, coarse, native_local, action, sigma)
        action = self.observation_action(observed, coarse, native_local, action, sigma, trust)
        retain_local = self.anchor == 'real_gain'
        current = native_local if retain_local else complex_iq(coarse)
        proposals = [] if trace else None
        states = [] if readout else None
        for index, prior in enumerate(physical.priors):
            adjoint = action.adjoint(observed - action(current))
            innovation = pair(adjoint)
            innovation = innovation / (innovation.square().mean((1, 2), keepdim=True) + 1e-6).sqrt()
            context, relaxation = self.condition(current, native_local, adjoint, noise[:, 0, 0],
                                                 index / (len(physical.priors) - 1), trust)
            prior_input = torch.cat((received, coarse, pair(context), innovation, noise), dim=1)
            prior_delta = prior(prior_input)
            proposal = complex_iq(coarse + SCALE * prior_delta) + (context - current)
            if index == len(physical.priors) - 1:
                proposal = self.terminal_proposal(proposal, prior_input, prior_delta, context, adjoint, trust)
            if proposals is not None:
                proposals.append(proposal)
            solved = weighted_map(action, observed, proposal, variance, steps=2, initial=context)
            if retain_local:
                candidate = context + relaxation * (solved - context)
                delta = candidate - native_local
                cap = (ANCHOR_EDIT_LIMIT * native_local.norm(dim=1, keepdim=True)
                       / delta.norm(dim=1, keepdim=True).clamp_min(1e-8)).clamp_max(1.)
                current = native_local + cap * delta
            else:
                current = solved + relaxation * (context - solved)
            if states is not None:
                states.append(current)
        output = local + scale * (current - native_local) if retain_local else scale * current
        restored = (output, local, output, relaxation)
        if proposals is not None:
            return restored, (torch.stack(proposals), scale, observed, action, sigma)
        if states is not None:
            earlier = tuple(local + scale * (state - native_local) if retain_local else scale * state for state in states[:-1])
            return restored, StageReadout((*earlier, output), scale, observed, complex_iq(coarse), action, sigma)
        return restored

    def forward(self, received, *, return_parts=False, routing=ROUTING):
        paired = received.ndim == 3
        if paired:
            if received.shape[1:] != (2, 256) or received.dtype != torch.float32:
                raise ValueError('Expected native float32 WiSig I/Q [B,2,256]')
            received = complex_iq(received)
        elif received.ndim != 2 or received.shape[1:] != (8192,) or received.dtype != torch.complex64:
            raise ValueError('Expected native complex64 LoRa I/Q [B,8192]')
        if routing != ROUTING or not len(received):
            raise ValueError('Expected nonempty native stage-conditioned input')
        output, local, posterior, relaxation = self.recover(received)
        values = (output, local, posterior)
        if paired:
            values = tuple(pair(value) for value in values)
        return (*values, relaxation) if return_parts else values[0]
