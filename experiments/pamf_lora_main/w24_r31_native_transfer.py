"""Estimate a packet-wide edit by combining measured native IQ innovations."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .w24_multiscale_phase import PhaseField
from .w24_observation_residual import CHIRP_POINTS, chirp_shape, nominal_chirp, offband_power, peer_reference
from .w24_r31_aperture_complement import cap_packet, packet_norm


PROPOSALS = 5


def smooth(wave, width):
    iq = torch.view_as_real(wave.contiguous()).flatten(0, 1).transpose(1, 2)
    local = F.avg_pool1d(iq, width, stride=1, padding=width // 2, count_include_pad=False)
    return torch.view_as_complex(local.transpose(1, 2).contiguous()).reshape_as(wave)


def crossfit_local(wave, even):
    """Estimate each IQ sample from nearby samples of the other parity."""
    even_power = F.avg_pool1d(even.float()[None, None], 25, stride=1, padding=12, count_include_pad=False)[0, 0]
    even_prior = smooth(wave * even, 25) / even_power
    odd_prior = smooth(wave * ~even, 25) / (1. - even_power)
    return torch.where(even, odd_prior, even_prior)


def native_budget(base, anchor, removed):
    old = base - anchor
    editable = chirp_shape(old, base)
    maximum = .5 * packet_norm(removed)
    fixed = packet_norm(old - editable)
    radius = (maximum.square() - fixed.square()).clamp_min(0.).sqrt()
    return editable, radius


def realize_edit(delta, base, old, radius, active):
    proposal = chirp_shape(delta, base)
    update = cap_packet(old + proposal, radius) - old
    return update * active[:, None]


class NativeTransfer(nn.Module):
    """Learn signed complex gains on narrow, broad, and cross-fitted evidence."""

    def __init__(self, *, with_peer, free_residual=False, peer_model=None):
        super().__init__()
        self.with_peer = with_peer
        self.free_residual = free_residual
        self.peer_model = peer_model
        self.gain = PhaseField(2 * PROPOSALS + 4, 2 * PROPOSALS + 2 * free_residual)
        self.register_buffer('chirp', nominal_chirp(), persistent=False)
        self.register_buffer('even', torch.arange(CHIRP_POINTS) % 2 == 0, persistent=False)
        self.register_buffer('boundary_distance', torch.linspace(-1., 1., CHIRP_POINTS).abs(), persistent=False)

    def innovations(self, observed, anchor, base):
        current, baseline, prior = (wave.unflatten(-1, (-1, CHIRP_POINTS)) * self.chirp.conj()
                                    for wave in (observed, base, anchor))
        missed = current - baseline
        narrow = smooth(missed, 33)
        local = crossfit_local(current, self.even) - baseline
        if self.with_peer:
            estimate = peer_reference if self.peer_model is None else self.peer_model
            peer, coherence = estimate(current)
            peer_delta = (peer - baseline) * coherence.sqrt()
        else:
            peer_delta, coherence = torch.zeros_like(current), torch.zeros_like(current.real)
        features = torch.stack((narrow, missed - narrow, local, prior - baseline, peer_delta), dim=2)
        return features, baseline, coherence

    def proposal(self, observed, anchor, base):
        features, baseline, coherence = self.innovations(observed, anchor, base)
        sigma = (offband_power(observed) / math.log(2.)).clamp_min(1e-5).sqrt()
        sigma = sigma[:, None, None]
        coarse = smooth(baseline, 9)
        axis = torch.where(coarse.abs() >= 1e-7, coarse / coarse.abs().clamp_min(1e-7), 1.)
        aligned = (features * axis.conj().unsqueeze(2) / sigma.unsqueeze(2)).flatten(0, 1)
        level = baseline.abs()
        cues = torch.stack(((level / sigma).log1p(), sigma.log().expand_as(level), coherence,
                            self.boundary_distance.expand_as(level)), dim=2).flatten(0, 1)
        inputs = torch.cat((aligned.real.asinh(), aligned.imag.asinh(), cues), dim=1)
        field = self.gain(inputs).tanh().unflatten(0, (len(base), -1))
        real, imag = field[:, :, :2 * PROPOSALS].chunk(2, dim=2)
        proposal = (features * torch.complex(real, imag)).sum(dim=2)
        if self.free_residual:
            residual = torch.complex(*field[:, :, 2 * PROPOSALS:].unbind(2))
            proposal = proposal + residual * sigma * axis
        return (proposal * self.chirp).flatten(-2)

    def forward(self, observed, anchor, base, old, radius, active):
        return realize_edit(self.proposal(observed, anchor, base), base, old, radius, active)
