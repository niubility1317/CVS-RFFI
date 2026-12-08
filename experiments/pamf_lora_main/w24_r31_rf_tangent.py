"""Separately preserve or estimate linearized RF coordinates of native IQ."""

import math

import torch
from torch import nn

from .w24_observation_residual import CHIRP_POINTS, chirp_shape, offband_power
from .w24_r31_aperture_complement import cap_packet, packet_norm
from .w24_r31_native_transfer import NativeTransfer, realize_edit


RF_TANGENT_ARMS = {'native_tangent_preserve': 'preserve', 'native_tangent_estimate': 'estimate'}
RF_COORDINATES = ('phase_slope', 'phase_curvature', 'image_inphase', 'image_quadrature')
RF_WEIGHT = .35
RF_TANGENT_METRICS = ('full_feasible_w24_mse', 'preserve_feasible_w24_mse', 'exact_tangent_energy_fraction',
                      *(f'{name}_parent_mse' for name in RF_COORDINATES),
                      *(f'{name}_restored_mse' for name in RF_COORDINATES))


def tangent_axes(base):
    """Orthonormalize real RF directions after removing the complex-gain axis."""
    reference = base.unflatten(-1, (-1, CHIRP_POINTS))
    time = torch.linspace(-1., 1., CHIRP_POINTS, device=base.device, dtype=base.real.dtype)
    phase = 1j * reference
    image = reference.conj()
    scale = reference.norm(dim=-1, keepdim=True)
    axes = []
    for raw in (phase * time, phase * time.square(), image, 1j * image):
        vector = chirp_shape(raw.flatten(-2), base).reshape_as(reference)
        for axis in axes:
            distance = (vector * axis.conj()).real.sum(-1, keepdim=True)
            vector = vector - distance * axis
        norm = vector.norm(dim=-1, keepdim=True)
        axes.append(torch.where(norm > (1e-5 * scale).clamp_min(1e-10), vector / norm.clamp_min(1e-10), 0.))
    return torch.stack(axes, dim=-2)


def tangent_coefficients(wave, axes):
    chirps = wave.unflatten(-1, (-1, CHIRP_POINTS))
    return (chirps.unsqueeze(-2) * axes.conj()).real.sum(-1)


def tangent_wave(coefficients, axes):
    return (coefficients.unsqueeze(-1) * axes).sum(-2).flatten(-2)


def without_tangents(wave, axes):
    return wave - tangent_wave(tangent_coefficients(wave, axes), axes)


def preserve_tangents(delta, base, old, radius, active, *, axes=None):
    if axes is None:
        axes = tangent_axes(base)
    retained = tangent_wave(tangent_coefficients(old, axes), axes)
    free = old - retained
    free_radius = (radius.square() - packet_norm(retained).square()).clamp_min(0.).sqrt()
    proposal = without_tangents(chirp_shape(delta, base), axes)
    return (cap_packet(free + proposal, free_radius) - free) * active[:, None]


def observation_sigma(observed):
    return (offband_power(observed) / math.log(2.)).clamp_min(1e-5).sqrt()[:, None, None]


def tangent_error(observed, base, update, teacher):
    axes = tangent_axes(base)
    difference = tangent_coefficients(update - teacher, axes) / observation_sigma(observed)
    return difference.square()


def tangent_loss(observed, base, update, teacher, active):
    error = tangent_error(observed, base, update, teacher).mean(dim=(-2, -1)).log1p()
    return (error * active).sum() / active.sum().clamp_min(1)


class RFTangentTransfer(NativeTransfer):
    def __init__(self, mode):
        super().__init__(with_peer=False, free_residual=True)
        self.mode = mode
        if mode == 'estimate':
            self.moments = nn.Sequential(nn.Linear(17, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 4))
            nn.init.zeros_(self.moments[-1].weight)
            nn.init.zeros_(self.moments[-1].bias)

    def forward(self, observed, anchor, base, old, radius, active):
        axes = tangent_axes(base)
        proposal = self.proposal(observed, anchor, base)
        if self.mode == 'preserve':
            return preserve_tangents(proposal, base, old, radius, active, axes=axes)

        sigma = observation_sigma(observed)
        measurement = tangent_coefficients(observed - base, axes) / sigma
        prior = tangent_coefficients(anchor - base, axes) / sigma
        packet_mean = measurement.mean(dim=1, keepdim=True).expand_as(measurement)
        packet_std = (measurement.var(dim=1, keepdim=True, unbiased=False) + 1e-6).sqrt().expand_as(measurement)
        features = torch.cat((measurement.asinh(), prior.asinh(), packet_mean.asinh(), packet_std.log1p(),
                              sigma.log().expand(-1, measurement.shape[1], -1)), dim=-1)
        prediction = tangent_wave(self.moments(features) * sigma, axes)
        delta = without_tangents(chirp_shape(proposal, base), axes) + prediction
        return realize_edit(delta, base, old, radius, active)
