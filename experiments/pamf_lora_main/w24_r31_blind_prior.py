"""Predict held-out native LoRa IQ before assimilating the same samples."""

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_restoration.models import Block
from .w24_observation_residual import CHIRP_POINTS, nominal_chirp, offband_power
from .w24_r31_fixed_dose import redirect_edit
from .w24_r31_native_transfer import realize_edit


BLIND_ARMS = {
    'native_blind_same_chirp': '20261209-phase1-lora-dura-r31-blind-same-chirp-s2026120773-r01',
    'native_blind_cross_chirp': '20261209-phase1-lora-dura-r31-blind-cross-chirp-s2026120773-r01',
}
BLIND_PARENT = 'native_spectral_bias_redraw'
BLIND_MODES = ('nominal', 'matched', 'native', 'blended')
BLIND_OBJECTIVE = 'r174_cross_fitted_native_signal_prior_v1'
FOLDS = 4
CHIRPS = 8


class Estimate(NamedTuple):
    mean: torch.Tensor
    axis: torch.Tensor
    diagonal_i: torch.Tensor
    diagonal_q: torch.Tensor
    correlation: torch.Tensor


def iq_covariance(i, q, correlation):
    cross = correlation * (i * q).sqrt()
    return cross, i * q - cross.square()


def assimilate(observed, prior, variance):
    """Condition a two-dimensional real Gaussian on an isotropic IQ measurement."""
    delta = (observed - prior.mean) * prior.axis.conj()
    i, q = prior.diagonal_i + variance, prior.diagonal_q + variance
    cross, _ = iq_covariance(prior.diagonal_i, prior.diagonal_q, prior.correlation)
    determinant = (i * q - cross.square()).clamp_min(1e-16)
    normalized = torch.complex(q * delta.real - cross * delta.imag,
                               i * delta.imag - cross * delta.real) / determinant
    return observed - prior.axis * (variance * normalized)


class MaskedPacketPrior(nn.Module):
    """Use staggered masks to withhold each native sample from every input feature."""

    def __init__(self, *, cross_chirp):
        super().__init__()
        self.cross_chirp = cross_chirp
        self.register_buffer('chirp', nominal_chirp(), persistent=False)
        phases = (torch.arange(CHIRPS)[:, None] + torch.arange(CHIRP_POINTS)) % FOLDS
        self.register_buffer('phases', phases, persistent=False)
        self.register_buffer('same_chirp', ~torch.eye(CHIRPS, dtype=torch.bool), persistent=False)
        self.register_buffer('position', torch.linspace(-1., 1., CHIRP_POINTS), persistent=False)
        self.local = Block(8, 24)
        self.compress = nn.Conv1d(24, 48, 12, stride=8, padding=2)
        self.coarse = nn.Sequential(Block(48, 48, dilation=2), Block(48, 48, dilation=4))
        self.norm = nn.LayerNorm(48)
        self.peer = nn.MultiheadAttention(48, 4, batch_first=True)
        self.decode = Block(72, 24)
        self.readout = nn.Conv1d(24, 5, 1)
        nn.init.normal_(self.readout.weight, std=.003)
        nn.init.zeros_(self.readout.bias)

    def visible_fields(self, wave, fold):
        heldout = self.phases == fold
        visible = torch.where(heldout, 0., wave * self.chirp.conj())
        scale = (visible.abs().square().sum(-1, keepdim=True) / (~heldout).sum(-1, keepdim=True))
        scale = scale.clamp_min(1e-12).sqrt()
        normalized = visible / scale
        channels = torch.stack((normalized.real, normalized.imag), dim=2).flatten(0, 1)
        support = F.avg_pool1d((~heldout)[:, None].to(channels.dtype), 9, stride=1, padding=4)
        local = F.avg_pool1d(channels, 9, stride=1, padding=4).unflatten(0, wave.shape[:2])
        template = torch.complex(*local.unbind(2)) / support.squeeze(1)
        level = template.abs()
        axis = torch.where(level > 1e-6, template / level.clamp_min(1e-6), 1.)
        deviation = (normalized - torch.where(heldout, 0., template)) * axis.conj()
        roughness = deviation.abs().square().mean(-1, keepdim=True).clamp_min(1e-8).log().expand_as(level)
        mask = (~heldout).expand_as(level)
        fields = torch.stack(
            (deviation.real.asinh(), deviation.imag.asinh(), level.log1p(), mask.to(level.dtype),
             self.position.expand_as(level), roughness, axis.real, axis.imag), dim=2,
        )
        return fields, template, axis, scale

    def fold_prior(self, wave, fold):
        fields, template, axis, scale = self.visible_fields(wave, fold)
        fine = self.local(fields.flatten(0, 1))
        coarse = self.coarse(self.compress(fine))
        bins = coarse.shape[-1]
        chirps = coarse.unflatten(0, wave.shape[:2]).permute(0, 3, 1, 2).flatten(0, 1)
        query = self.norm(chirps)
        mask = None if self.cross_chirp else self.same_chirp
        mixed, _ = self.peer(query, query, query, attn_mask=mask, need_weights=False)
        combined = (chirps + mixed).unflatten(0, (len(wave), bins)).permute(0, 2, 3, 1).flatten(0, 1)
        dense = F.interpolate(combined, size=CHIRP_POINTS, mode='linear', align_corners=False)
        decoded = self.readout(self.decode(torch.cat((dense, fine), dim=1))).unflatten(0, wave.shape[:2])
        i, q, log_i, log_q, correlation = decoded.unbind(2)
        mean = (template + .5 * torch.complex(i.tanh(), q.tanh()) * axis) * scale * self.chirp
        i_var, q_var = ((value - 5.).clamp(-10., 1.).exp() * scale.square() for value in (log_i, log_q))
        return Estimate(mean, axis * self.chirp, i_var, q_var, .9 * correlation.tanh())

    def predict(self, wave):
        outputs = tuple(self.fold_prior(wave, fold) for fold in range(FOLDS))
        return Estimate(*(sum(torch.where(self.phases == fold, array, 0.)
                              for fold, array in enumerate(field)) for field in zip(*outputs, strict=True)))

    def forward(self, inputs, nominal, origin):
        observed, _, base, old, radius, active = inputs
        prior = self.predict(observed.unflatten(-1, (CHIRPS, CHIRP_POINTS)))
        noise_variance = (offband_power(observed) / (2. * math.log(2.))).clamp_min(1e-8)[:, None, None]
        posterior = assimilate(observed.reshape_as(prior.mean), prior, noise_variance).flatten(-2)
        proposal = posterior - base
        matched = redirect_edit(proposal - origin, origin, nominal, base, old, radius, active)
        native = realize_edit(proposal, base, old, radius, active)
        blended = realize_edit(.5 * (nominal + proposal), base, old, radius, active)
        return (nominal, matched, native, blended), prior, posterior


def prior_objective(prior, reference, mask):
    """Use the exact simulator signal and only held-out samples in the likelihood."""
    error = (reference - prior.mean) * prior.axis.conj()
    i, q, corr = prior.diagonal_i, prior.diagonal_q, prior.correlation
    cross, determinant = iq_covariance(i, q, corr)
    exponent = (q * error.real.square() + i * error.imag.square() - 2. * cross * error.real * error.imag)
    likelihood = .5 * (exponent / determinant.clamp_min(1e-16) + determinant.clamp_min(1e-16).log())
    relative = error.abs().square() / reference.abs().square().mean(dim=-1, keepdim=True).clamp_min(1e-6)
    return (likelihood + .25 * relative)[..., mask].mean()
