"""Use held-out samples of phase-aligned peer windows as denoising evidence."""

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .factorized_iq_restore import ConvStack, iq, power
from .overlap_innovation_iq_model import Frames
from .source_pair_consistency_model import soft_clip
from .structure_projected_iq_model import (ARMS as STRUCTURE_ARMS, FRAME_LENGTHS, StructureRestorer,
                                            components, structure_loss)
from .trace_dose_iq_model import expand_window, window_mean


ARMS = ("cross_window_complex", "cross_window_spectral")
NEIGHBORS = 6


def opposite_fold(query, held_out, fallback, threshold, temperature):
    """Match and calibrate phase on one fold, transport the other fold's samples."""
    norm = query.abs().square().sum(-1).clamp_min(1e-8).sqrt()
    unit = query / norm[:, :, None]
    correlation = unit @ unit.conj().transpose(1, 2)
    n = query.shape[1]
    diagonal = torch.eye(n, device=query.device, dtype=torch.bool)
    similarity = correlation.abs().masked_fill(diagonal, -1.)
    values, indices = similarity.topk(min(NEIGHBORS, n - 1), dim=-1)
    weights = temperature * (values - threshold)
    weights = F.pad(weights, (0, 1)).softmax(-1)[..., :-1]
    transport = correlation.gather(-1, indices)
    phase = transport / transport.abs().clamp_min(1e-6)
    batch = torch.arange(len(query), device=query.device)[:, None, None]
    gain = (norm[:, :, None] / norm[batch, indices]).clamp(.5, 2.)
    donors = held_out[batch, indices] * (gain * phase)[..., None]
    delta = (weights[..., None] * (donors - fallback[:, :, None])).sum(2)
    mass = weights.sum(-1)
    bins = torch.arange(n, device=query.device)[None, :, None]
    distance = (weights * (indices - bins).abs()).sum(-1) / mass.clamp_min(1e-8)
    return delta, mass, distance


def peer_evidence(received, fallback, length, bias, temperature):
    x = received.unflatten(-1, (-1, length))
    f = fallback.unflatten(-1, (-1, length))
    # More candidate windows increase chance matches. The learned bias adjusts the null candidate.
    threshold = min(.83, .42 + .36 * math.sqrt(math.log(x.shape[1]) / (length / 2.))) + .20 * bias.tanh()
    odd, mass_odd, distance_odd = opposite_fold(x[..., ::2], x[..., 1::2], f[..., 1::2], threshold, temperature)
    even, mass_even, distance_even = opposite_fold(x[..., 1::2], x[..., ::2], f[..., ::2], threshold, temperature)
    return (torch.stack((even, odd), -1).flatten(1),
            torch.stack((mass_even, mass_odd), -1).repeat_interleave(length // 2, -2).flatten(1),
            .5 * length * (distance_even + distance_odd))


class Front(NamedTuple):
    local: torch.Tensor
    guide: torch.Tensor
    window_weight: torch.Tensor
    dose: torch.Tensor
    support: tuple
    distance: tuple


class CrossWindowRestorer(StructureRestorer):
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("Unknown cross-window observation model")
        super().__init__(STRUCTURE_ARMS[1])
        self.real_projection = arm == ARMS[1]
        self.threshold_bias = nn.Parameter(torch.zeros(2))
        self.temperature_logit = nn.Parameter(torch.zeros(2))
        self.peer_gate = ConvStack(14, 2, (1, 4, 16, 48))

    def observation_noise(self, frames, y, base):
        local = y + .70 * self.guide(base)
        temperature = 10 + 18 * self.temperature_logit.sigmoid()
        (short, short_mass, short_range), (long, long_mass, long_range) = (
            peer_evidence(y, local, length, bias, temp)
            for length, bias, temp in zip(FRAME_LENGTHS, self.threshold_bias, temperature, strict=True)
        )
        features = torch.cat((base, iq(short), iq(long), short_mass[:, None], long_mass[:, None]), 1)
        weight, dose = self.peer_gate(features).sigmoid().unbind(1)
        if self.real_projection:
            short = components(local, short, FRAME_LENGTHS[0])[0]
            long = components(local, long, FRAME_LENGTHS[1])[0]
        peer = short + weight * (long - short)
        guide = local + dose * soft_clip(peer, .7)
        noise, log, _ = self.gain(frames, y, guide, innovation_phase=True, quadratic=False)
        return noise, log, Front(local, guide, weight, dose, (short_mass, long_mass), (short_range, long_range))

    def matched_measurements(self, received, state):
        y = received / state.raw.scale
        local_noise, _, _ = self.gain(Frames(y), y, state.raw.front.local, innovation_phase=True, quadratic=False)
        borrowed = y - state.measured
        local = state.activity * local_noise
        borrowed_rms = window_mean(borrowed.abs().square()).clamp_min(1e-16).sqrt()
        local_rms = window_mean(local.abs().square()).clamp_min(1e-16).sqrt()
        common = (borrowed_rms > 1e-6) & (local_rms > 1e-6)
        match = local * expand_window(common * borrowed_rms / local_rms)
        return y - match, y - borrowed * expand_window(common)


def peer_loss(model, state, observed, clean, reference, signal, active, probes, ends, **labels):
    loss = structure_loss(model, state, observed, clean, reference, signal, active, probes, ends, **labels)
    target = signal / state.raw.scale
    y = observed / state.raw.scale
    noise = y - target
    actual = y - state.measured
    cost = window_mean((actual - noise).abs().square())
    variance = window_mean(noise.abs().square())
    excess = (cost - variance).relu() / (.018 + variance)
    front = state.raw.front
    guide_cost = power(front.guide - target) / (.035 + power(noise))
    return loss + .30 * guide_cost.mean() + .35 * excess.mean()


def training_loss(model, y, _second, clean, reference, signal, active, p, ap, ah, ends, **labels):
    return peer_loss(model, model(y, details=True), y, clean, reference, signal, active, (p, ap, ah), ends, **labels)
