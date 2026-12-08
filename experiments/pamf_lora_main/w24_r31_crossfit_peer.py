"""Recover packet-local peer evidence using independent samples for fit and validation."""

import torch
from torch import nn

from .w24_observation_residual import CHIRP_POINTS


PEER_LEGACY_ARM = 'native_peer_legacy'
PEER_FIT_ARMS = {PEER_LEGACY_ARM: 1, 'native_peer_scalar': 1, 'native_peer_fir': 5}


class CrossFittedPeer(nn.Module):
    """Fit a complex inter-chirp transfer on one parity and predict the other."""

    def __init__(self, taps):
        super().__init__()
        self.register_buffer('sample', torch.arange(CHIRP_POINTS, dtype=torch.float32), persistent=False)
        offsets = torch.arange(taps) - taps // 2
        index = torch.arange(CHIRP_POINTS // 2)[:, None] + offsets
        self.register_buffer('index', index.clamp(0, CHIRP_POINTS // 2 - 1), persistent=False)
        self.register_buffer('identity', torch.eye(taps), persistent=False)

    def _carrier(self, witness):
        fit = witness[..., ::2]
        lag = (fit[..., 1:] * fit[..., :-1].conj()).mean(-1, keepdim=True)
        angle = .25 * torch.angle(lag) * self.sample
        return torch.polar(torch.ones_like(angle), angle)

    def _fold(self, chirps, parity, distinct):
        witness = chirps[..., 1 - parity::2]
        carrier = self._carrier(witness)
        aligned = chirps * carrier.conj()
        witness = aligned[..., 1 - parity::2]
        fit_target = witness[..., ::2]
        center = fit_target.mean(-1, keepdim=True)
        fit_target = (fit_target - center).transpose(1, 2)
        validation = (witness[..., 1::2] - center).transpose(1, 2)

        design = witness[..., self.index]
        fit_design = design[..., ::2, :]
        origin = fit_design.mean(-2, keepdim=True)
        fit_design = fit_design - origin
        gram = fit_design.mH @ fit_design / fit_design.shape[-2]
        energy = gram.diagonal(dim1=-2, dim2=-1).real.mean(-1).clamp_min(1e-5)
        regularizer = .05 * energy[..., None, None] * self.identity
        moment = fit_design.mH @ fit_target[:, None] / fit_design.shape[-2]
        weights, _ = torch.linalg.solve_ex(gram + regularizer, moment)

        validated = (design[..., 1::2, :] - origin) @ weights
        risk = (validated - validation[:, None]).abs().square().mean(-2)
        null = validation.abs().square().mean(-2)
        confidence = (null[:, None] - risk).clamp_min(0.) / null[:, None].clamp_min(1e-8) * distinct
        support = confidence.sum(1)[..., None]
        readout = (aligned[..., parity::2][..., self.index] - origin) @ weights
        combined = (readout * confidence[..., None, :]).sum(1).transpose(1, 2)
        estimate = center + combined / support.clamp_min(1e-8)
        return estimate * carrier[..., parity::2], (support / (chirps.shape[1] - 1)).expand_as(estimate.real)

    @torch.no_grad()
    def forward(self, chirps):
        distinct = ~torch.eye(chirps.shape[1], device=chirps.device, dtype=torch.bool)
        halves = (self._fold(chirps, parity, distinct) for parity in (0, 1))
        return tuple(torch.stack(parts, dim=-1).flatten(-2) for parts in zip(*halves, strict=True))
