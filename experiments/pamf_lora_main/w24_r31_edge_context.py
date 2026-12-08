"""Correct native LoRa edges within the null space of the W24 center filter."""

import torch
from torch import nn
from torch.nn import functional as F

from .w24_observation_residual import CHIRP_POINTS, offband_power
from .w24_r31_aperture_complement import EDGE


WINDOW = 64
MIN_EDGE_RESPONSE = .12


def windows(wave):
    chirps = wave.unflatten(-1, (-1, CHIRP_POINTS))
    return torch.stack((chirps[..., :WINDOW], chirps[..., -WINDOW:].flip(-1)), dim=-2)


def packet(edit):
    first, last = edit.unbind(-2)
    return (F.pad(first, (0, CHIRP_POINTS - WINDOW))
            + F.pad(last.flip(-1), (CHIRP_POINTS - WINDOW, 0))).flatten(-2)


def center_null_basis(frontend):
    """Find orthogonal, local directions that have a measurable edge response."""
    indices = frontend.indices.detach().cpu()
    taps = frontend.taps.detach().cpu().double().expand_as(indices).flatten(0, 1)
    sample_ids = torch.arange(indices.shape[0] * CHIRP_POINTS)
    native_windows = windows(sample_ids).reshape(-1, WINDOW)
    first, last = frontend.edges.cpu().split(EDGE, dim=-1)
    if not torch.equal(windows(sample_ids)[..., :EDGE], torch.stack((first, last.flip(-1)), dim=-2)):
        raise ValueError('Unexpected W24 native edge indices')
    indices = indices.flatten(0, 1)
    bases = []
    for ids in native_windows:
        offsets = (indices - ids[0]) * int(ids[1] - ids[0])
        touches = (offsets >= 0) & (offsets < WINDOW) & taps.ne(0)
        rows = touches.any(-1)
        regions = torch.zeros((int(rows.sum()), WINDOW), dtype=torch.float64)
        regions.scatter_add_(1, offsets[rows].masked_fill(~touches[rows], 0), taps[rows] * touches[rows])
        _, strength, directions = torch.linalg.svd(regions, full_matrices=True)
        rank = int((strength > 1e-10).sum())
        null = directions[rank:].T
        localized, visibility, _ = torch.linalg.svd(null @ null[:EDGE].T, full_matrices=False)
        keep = visibility > MIN_EDGE_RESPONSE
        if not keep.any():
            raise ValueError('W24 has no locally controllable edge direction')
        bases.append(F.pad(localized[:, keep].T, (0, 0, 0, EDGE - int(keep.sum()))))
    return torch.stack(bases).unflatten(0, (-1, 2)).to(torch.complex64)


def energy(wave, dims):
    return (wave.real.square() + wave.imag.square()).sum(dim=dims)


class EdgeGeometry(nn.Module):
    def __init__(self, frontend, *, preserve_center=True):
        super().__init__()
        if preserve_center:
            basis = center_null_basis(frontend)
        else:
            # Direct edge edits write only to raw edge samples and may affect FIR readouts.
            basis = torch.eye(EDGE, WINDOW, dtype=torch.complex64).expand(len(frontend.indices), 2, -1, -1).contiguous()
        self.register_buffer('basis', basis, persistent=False)

    def encode(self, edit):
        return (self.basis @ edit.unsqueeze(-1)).squeeze(-1)

    def decode(self, coords):
        return (coords.unsqueeze(-2) @ self.basis).squeeze(-2)

    @staticmethod
    def preserve_gain(coords, gain):
        return coords - gain * (gain.conj() * coords).sum(dim=(-2, -1), keepdim=True)

    def inputs(self, terms, base):
        observed, measured, anchor, removed, active = terms
        base_window = windows(base)
        base_coords = self.encode(base_window)
        norm = energy(base_coords, (-2, -1)).sqrt().clamp_min(1e-7)
        gain = base_coords / norm[..., None, None]
        old_edit = base - anchor
        old = self.preserve_gain(self.encode(windows(old_edit)), gain)
        # The parent may already use its entire budget. Reallocate its component in
        # the same subspace, retaining the perpendicular edit and all center readouts.
        available = .25 * energy(removed.to(torch.complex128), -1) - energy(old_edit.to(torch.complex128), -1)
        radius = (available + energy(old.to(torch.complex128), (-3, -2, -1))).clamp_min(0).sqrt().to(base.real.dtype)
        sigma = (offband_power(observed) / .6931471805599453).sqrt().clamp(.01, .5)
        axis = base_window / base_window.abs().clamp_min(1e-6)
        axis = torch.where(base_window.abs() >= 1e-6, axis, 1.)
        cues = torch.stack((windows(observed - base), windows(measured - base), windows(old_edit), base_window), dim=-1)
        normalized = cues * axis.conj()[..., None] / sigma[:, None, None, None, None]
        iq = torch.view_as_real(normalized).flatten(-2).clamp(-20., 20.)
        phase_step = F.pad(axis[..., 1:] * axis[..., :-1].conj(), (1, 0), value=1.)
        level = sigma.log()[:, None, None, None, None].expand(*iq.shape[:-1], 1)
        features = torch.cat((iq, torch.view_as_real(phase_step.contiguous()), level), dim=-1)
        return features, axis, sigma, old, gain, radius, active

    def apply(self, proposal, old, gain, radius, active):
        total = old + self.preserve_gain(proposal, gain)
        norm = (energy(total, (-3, -2, -1)) + 1e-16).sqrt()
        alpha = (radius / norm).clamp(max=1.)
        update = alpha[:, None, None, None] * total - old
        return self.decode(update) * active[:, None, None, None]


class EdgeHead(nn.Module):
    def __init__(self, *, context):
        super().__init__()
        self.context = context
        layers = [nn.Conv1d(12, 24, 5, padding=2), nn.SiLU()]
        for spacing in (1, 2, 4, 8, 16):
            layers.extend((nn.Conv1d(24, 24, 3, padding=spacing, dilation=spacing), nn.SiLU()))
        self.features = nn.Sequential(*layers)
        self.output = nn.Conv1d(24, 2, 1)
        with torch.no_grad():
            self.output.weight.mul_(.1)
            self.output.bias.zero_()

    def forward(self, geometry, features, axis, sigma, old, gain, radius, active):
        if not self.context:
            features = F.pad(features[..., :EDGE, :], (0, 0, 0, WINDOW - EDGE))
        pos = torch.linspace(0, 1, WINDOW, device=features.device, dtype=features.dtype)
        pos = pos.expand(*features.shape[:-1]).unsqueeze(-1)
        cues = torch.cat((features, pos), dim=-1).flatten(0, 2).transpose(1, 2)
        result = self.output(self.features(cues))[..., :EDGE].transpose(1, 2).contiguous()
        correction = torch.view_as_complex(result).reshape(*axis.shape[:-1], EDGE)
        edges = correction * axis[..., :EDGE] * sigma[:, None, None, None]
        proposal = geometry.encode(F.pad(edges, (0, WINDOW - EDGE)))
        return geometry.apply(proposal, old, gain, radius, active)
