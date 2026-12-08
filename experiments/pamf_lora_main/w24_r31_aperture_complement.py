"""Estimate a new W24 correction and lift it into the recorded native IQ."""

from copy import deepcopy
import math

import torch
from torch import nn

from .w24_multiscale_phase import PhaseField, cap_chirp_edit
from .w24_observation_residual import CHIRP_POINTS, offband_power


CENTER = 384
EDGE = 24
TILE = 24
W24 = CENTER + 2 * EDGE
SYNTHESIS_RIDGE = .01
ARMS = ('aperture_full', 'aperture_complement')


class ApertureLift(nn.Module):
    def __init__(self, frontend):
        super().__init__()
        self.register_buffer('indices', frontend.indices.detach(), persistent=False)
        self.register_buffer('taps', frontend.taps.detach(), persistent=False)
        self.register_buffer('edges', frontend.edges.detach(), persistent=False)
        chirps = len(self.indices)
        starts = torch.arange(chirps, device=self.indices.device) * CHIRP_POINTS
        offsets = self.indices - starts[:, None, None]
        expected = torch.cat((torch.arange(EDGE, device=starts.device),
                              torch.arange(CHIRP_POINTS - EDGE, CHIRP_POINTS, device=starts.device)))
        if self.indices.shape[1] != CENTER or not torch.equal(self.edges, starts[:, None] + expected):
            raise ValueError('Unexpected W24 center and boundary layout')
        other_chirp = (offsets < 0) | (offsets >= CHIRP_POINTS)
        elsewhere = offsets.remainder(CHIRP_POINTS)
        if (other_chirp & (elsewhere >= EDGE) & (elsewhere < CHIRP_POINTS - EDGE) & self.taps.ne(0)).any():
            raise ValueError('W24 filter crosses into another chirp interior')
        internal = (offsets >= EDGE) & (offsets < CHIRP_POINTS - EDGE)
        target = (offsets - EDGE).masked_fill(~internal, 0)
        weight = self.taps.double().expand_as(offsets) * internal
        matrix = torch.zeros((chirps, CENTER, CHIRP_POINTS - 2 * EDGE), device=starts.device, dtype=torch.float64)
        matrix.scatter_add_(-1, target, weight)
        if not torch.equal(matrix, matrix[:1].expand_as(matrix)):
            raise ValueError('Expected the same W24 interior operator for every chirp')
        matrix = matrix[0]
        # Edge coordinates are fixed. A ridge limits amplification of poorly
        # observed interior directions near the FIR support boundaries.
        unit = torch.eye(CENTER, device=matrix.device, dtype=matrix.dtype)
        lift = torch.linalg.solve(matrix @ matrix.T + SYNTHESIS_RIDGE * unit, matrix).float()
        if not torch.isfinite(lift).all():
            raise ValueError('Nonfinite W24 interior synthesis')
        self.register_buffer('interior_lift', lift, persistent=False)

    def aperture(self, wave):
        center = (wave[..., self.indices] * self.taps).sum(-1)
        return torch.cat((center, wave[..., self.edges]), dim=-1)

    def forward(self, edit):
        start, end = edit[..., CENTER:].split(EDGE, dim=-1)
        empty = edit.new_zeros((*edit.shape[:-1], CHIRP_POINTS - 2 * EDGE))
        edge_wave = torch.cat((start, empty, end), dim=-1).flatten(-2)
        remainder = edit[..., :CENTER] - self.aperture(edge_wave)[..., :CENTER]
        interior = torch.complex(remainder.real @ self.interior_lift, remainder.imag @ self.interior_lift)
        return torch.cat((start, interior, end), dim=-1).flatten(-2)


def tile_coordinates(wave):
    return torch.view_as_real(wave.contiguous()).reshape(*wave.shape[:-1], W24 // TILE, 2 * TILE)


def complex_tiles(coords):
    return torch.view_as_complex(coords.reshape(*coords.shape[:-2], W24, 2).contiguous())


def complement_basis(edits, *, compact=False):
    rows = tile_coordinates(edits).transpose(2, 3)
    magnitude = rows.norm(dim=-1, keepdim=True)
    directions = rows / magnitude.clamp_min(1e-10)
    if compact:
        # Solve only the 3-by-3 Gram system, in FP64 to preserve the small axes.
        vectors = directions.double()
        values, rotations = torch.linalg.eigh(vectors @ vectors.transpose(-1, -2))
        rotated = rotations.transpose(-1, -2) @ vectors
        normalized = rotated / values.clamp_min(4e-10).sqrt()[..., None]
        return (normalized * (values > 4e-10)[..., None]).to(rows.dtype)
    _, rank, axes = torch.linalg.svd(directions, full_matrices=False)
    return axes * (rank > 2e-5)[..., None]


def drop_span(wave, basis):
    coordinates = tile_coordinates(wave).unsqueeze(-1)
    projected = coordinates - basis.transpose(-1, -2) @ (basis @ coordinates)
    return complex_tiles(projected.squeeze(-1))


def gain_basis(anchor, span=None):
    gain = (anchor, 1j * anchor)
    if span is not None:
        gain = tuple(drop_span(wave, span) for wave in gain)
    real, quadrature = (torch.view_as_real(wave.contiguous()).flatten(-2) for wave in gain)
    axis = real / real.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    orthogonal = quadrature - (quadrature * axis).sum(-1, keepdim=True) * axis
    second = orthogonal / orthogonal.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return torch.stack((axis, second), dim=-2)


def restrict(edit, gains, budget, active, span=None):
    if span is not None:
        edit = drop_span(edit, span)
    real = torch.view_as_real(edit.contiguous()).flatten(-2).unsqueeze(-1)
    real = real - gains.transpose(-1, -2) @ (gains @ real)
    edit = torch.view_as_complex(real.reshape(*edit.shape, 2).contiguous())
    ratio = budget / edit.norm(dim=-1, keepdim=True).clamp_min(1e-10)
    return edit * ratio.clamp_max(1.) * active[:, None, None]


class ApertureHeads(nn.Module):
    def __init__(self):
        super().__init__()
        initial = PhaseField(11, 2)
        self.arms = nn.ModuleDict({arm: deepcopy(initial) for arm in ARMS})

    def forward(self, features, axis, sigma, budget, active, all_gains, free_gains, span, arm):
        # Convolutions do not cross the W24 center or either physical edge.
        field = self.arms[arm]
        uv = [field(segment.flatten(0, 1)).unflatten(0, axis.shape[:2])
              for segment in features.split((CENTER, EDGE, EDGE), dim=-1)]
        u, v = torch.cat(uv, dim=-1).tanh().unbind(2)
        proposal = torch.complex(u, v) * axis * sigma
        if arm == 'aperture_complement':
            edit = restrict(proposal, free_gains, budget, active, span)
        else:
            edit = restrict(proposal, all_gains, budget, active)
        return edit


@torch.no_grad()
def shape_inputs(aperture, terms, controls, *, start_at_r31=False, compact=None):
    observed, measured, anchor, _, active = terms
    received, denoised, r31, *old = (aperture.aperture(wave) for wave in (observed, measured, anchor, *controls))
    r89 = old[-1]
    base, auxiliary = (r31, r89) if start_at_r31 else (r89, r31)
    original = torch.stack([old[i] - r31 for i in range(3)], dim=2)
    span = complement_basis(original, compact=start_at_r31 if compact is None else compact)
    level = base.abs()
    axis = torch.where(level > 1e-8, base / level.clamp_min(1e-8), 1.)
    sigma = (offband_power(observed) / math.log(2.)).clamp_min(1e-6).sqrt()[:, None, None]
    physical = [(wave - base) * axis.conj() / sigma for wave in (received, denoised, auxiliary)]
    consensus = physical[-1].mean(1, keepdim=True).expand_as(base)
    features = [part.asinh() for wave in (*physical, consensus) for part in (wave.real, wave.imag)]
    center = torch.arange(W24, device=base.device) < CENTER
    features += [(level / sigma).log1p(), sigma.log().expand_as(level), center.to(level.dtype).expand_as(level)]
    budget = .75 * (r89 - r31).norm(dim=-1, keepdim=True)
    features = (torch.stack(features, dim=2), axis, sigma, budget, active,
                gain_basis(base), gain_basis(base, span), span)
    return features, base


class FrozenComplement(nn.Module):
    def __init__(self, parent, aperture, heads, *, start_at_r31=False):
        super().__init__()
        self.parent = parent
        self.aperture = aperture
        self.heads = heads
        self.start_at_r31 = start_at_r31

    def forward(self, *terms):
        controls = self.parent(*terms)
        inputs, _ = shape_inputs(self.aperture, terms, controls, start_at_r31=self.start_at_r31)
        base = terms[2] if self.start_at_r31 else controls[-1]
        removed = terms[3]
        additional = tuple(base + native_edit(self.aperture, self.heads(*inputs, arm), removed)
                           for arm in ARMS)
        return (*controls, *additional)


def native_edit(lift, desired, removed):
    return cap_chirp_edit(lift(desired), .5 * removed)


def packet_norm(wave):
    dtype = torch.complex128 if wave.is_complex() else torch.float64
    return wave.flatten(1).to(dtype).norm(dim=-1)


def scale_packet(wave, factor):
    return wave * factor.to(wave.real.dtype).reshape((-1,) + (1,) * (wave.ndim - 1))


def cap_packet(wave, radius):
    norm = packet_norm(wave)
    factor = (radius / norm.clamp_min(torch.finfo(norm.dtype).tiny)).clamp_max(1.)
    return scale_packet(wave, factor)
