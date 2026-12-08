"""Estimate native LoRa residuals from time and frequency evidence."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_restoration.models import complex_iq, pair

from .w24_observation_residual import (
    CHIRP_POINTS, chirp_shape, nominal_chirp, offband_power, split_local_quadrature,
)


def cap_chirp_edit(edit, radius_source):
    shape = edit.unflatten(-1, (-1, CHIRP_POINTS))
    radius = torch.linalg.vector_norm(radius_source.reshape_as(shape), dim=-1, keepdim=True)
    norm = torch.linalg.vector_norm(shape, dim=-1, keepdim=True)
    return (shape * (radius / norm.clamp_min(1e-12)).clamp_max(1.)).flatten(-2)


class PhaseField(nn.Module):
    def __init__(self, inputs, outputs, *, circular=False):
        super().__init__()
        self.entry = nn.Conv1d(inputs, 32, 1)
        padding = 'circular' if circular else 'zeros'
        self.context = nn.ModuleList(
            nn.Conv1d(32, 32, 5, dilation=lag, padding=2 * lag, padding_mode=padding)
            for lag in (1, 4, 16, 64)
        )
        self.output = nn.Conv1d(32, outputs, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, values):
        features = self.entry(values)
        for layer in self.context:
            features = features + .5 * F.silu(layer(features))
        return self.output(F.silu(features))


class MultiscalePhaseResidual(nn.Module):
    """Add full-band detail while keeping the frozen observer gain."""

    def __init__(self, parent, *, complex_shape=False):
        super().__init__()
        self.parent = parent.eval().requires_grad_(False)
        self.complex_shape = complex_shape
        self.refinement = nn.ModuleDict({
            'temporal': PhaseField(7, 2 if complex_shape else 1),
            'spectral': PhaseField(8, 2, circular=True),
        })
        self.register_buffer('chirp', nominal_chirp(), persistent=False)
        self.register_buffer('bins', torch.arange(CHIRP_POINTS), persistent=False)

    @torch.no_grad()
    def parent_terms(self, observed, predicted):
        removed, _, log_variance = self.parent.residual_and_baseline(observed, predicted)
        return removed, log_variance

    @staticmethod
    def phase_target(delta, measured):
        return chirp_shape(split_local_quadrature(delta, measured)[1], measured)

    def project_edit(self, delta, measured):
        return chirp_shape(delta, measured) if self.complex_shape else self.phase_target(delta, measured)

    def removed_delta(self, observed, predicted, removed, log_variance):
        measured = observed - removed
        sigma = (offband_power(observed) / math.log(2)).clamp_min(1e-5).sqrt()[:, None, None]
        wave, measurement, model = (x.unflatten(-1, (-1, CHIRP_POINTS)) for x in (observed, measured, predicted))
        level = sigma.log().expand_as(measurement.real)
        variance = (log_variance[:, None, None] / 8).expand_as(level)
        amplitude = measurement.abs()
        axis = torch.where(amplitude > 1e-8, measurement / amplitude.clamp_min(1e-8), 1.)

        innovations = (wave - measurement, model - measurement)
        time_iq = [pair((x * axis.conj() / sigma).flatten(0, 1)).asinh() for x in innovations]
        time_context = torch.stack(((amplitude / sigma).log1p(), level, variance), dim=-2).flatten(0, 1)
        coordinates = self.refinement['temporal'](torch.cat((*time_iq, time_context), dim=1))
        if self.complex_shape:
            coordinate_edit = complex_iq(coordinates.tanh()).reshape_as(measurement)
            time_edit = axis * (coordinate_edit * sigma)
        else:
            radial_phase = coordinates.reshape_as(amplitude)
            time_edit = 1j * axis * (radial_phase.tanh() * sigma)

        spectra = [torch.fft.fft(x * self.chirp.conj(), norm='ortho') for x in (measurement, *innovations)]
        center = spectra[0].abs().argmax(-1, keepdim=True)
        align = (self.bins + center) % CHIRP_POINTS
        peak = spectra[0].gather(-1, center)
        carrier_phase = torch.where(peak.abs() > 1e-8, peak / peak.abs().clamp_min(1e-8), 1.)
        spectral_iq = [pair((x.gather(-1, align) * carrier_phase.conj() / sigma).flatten(0, 1)).asinh()
                       for x in spectra]
        spectral_context = torch.stack((level, variance), dim=-2).flatten(0, 1)
        update = self.refinement['spectral'](torch.cat((*spectral_iq, spectral_context), dim=1)).tanh()
        spectrum_edit = complex_iq(update).reshape_as(spectra[0]) * carrier_phase * sigma
        spectrum_edit = spectrum_edit.gather(-1, (self.bins - center) % CHIRP_POINTS)
        wave_edit = (time_edit + torch.fft.ifft(spectrum_edit, norm='ortho') * self.chirp).flatten(-2)
        projected = self.project_edit(wave_edit, measured)
        # Bound the proposed edit by the power already assigned to noise.
        return cap_chirp_edit(projected, removed)

    def forward(self, observed, predicted):
        removed, variance = self.parent_terms(observed, predicted)
        return removed + self.removed_delta(observed, predicted, removed, variance)
