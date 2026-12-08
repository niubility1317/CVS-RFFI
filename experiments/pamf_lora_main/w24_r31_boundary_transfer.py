"""Recover the two chirp boundaries with an optional adjacent-chirp observation."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .w24_observation_residual import CHIRP_POINTS
from .w24_r31_aperture_complement import CENTER, EDGE
from .w24_r31_joint import EDGE_SPAN, carrier_frame
from .w24_r31_local_direction import DirectionReadout, LocalDirectionTransfer
from .w24_r31_native_transfer import realize_edit


BOUNDARY_ARMS = {'native_boundary_direct': False, 'native_boundary_paired': True}
BOUNDARY_OBJECTIVE = 'r155_native_chirp_boundary_v1'
BOUNDARY_METRICS = ('boundary_parent_w24_mse', 'boundary_increment_alignment', 'boundary_increment_rms',
                    'boundary_edge_mse', 'boundary_parent_edge_mse')
CONTEXT_POINTS = 128
PEER_CHANNELS = (4, 5, 10, 11)


def oriented_edges(chirps):
    """Position zero is the physical boundary on either side of a chirp."""
    return torch.stack((chirps[..., :CONTEXT_POINTS], chirps[..., -CONTEXT_POINTS:].flip(-1)), dim=2)


def adjacent_edges(edges):
    starts, ends = edges.unbind(dim=2)
    previous = torch.cat((torch.zeros_like(ends[:, :1]), ends[:, :-1]), dim=1)
    following = torch.cat((starts[:, 1:], torch.zeros_like(starts[:, :1])), dim=1)
    return torch.stack((previous, following), dim=2)


class BoundaryTransfer(nn.Module):
    def __init__(self, *, paired):
        super().__init__()
        self.paired = paired
        self.baseline = LocalDirectionTransfer(free=False, regional=True).eval().requires_grad_(False)
        width = 48
        self.stem = nn.Conv1d(15, width, kernel_size=5, padding=2)
        self.layers = nn.ModuleList(
            nn.Conv1d(width, width, kernel_size=5, dilation=rate, padding=2 * rate) for rate in (1, 4, 16))
        self.output = nn.Conv1d(width, 2, kernel_size=1)
        nn.init.normal_(self.output.weight, std=.003)
        nn.init.zeros_(self.output.bias)
        with torch.no_grad():
            self.stem.weight[:, PEER_CHANNELS, :] = 0.
        fade = (.5 + .5 * torch.cos(torch.linspace(0., math.pi, 16)))
        self.register_buffer('taper', torch.cat((torch.ones(EDGE_SPAN - len(fade)), fade)), persistent=False)
        self.register_buffer('position', torch.linspace(0., 1., CONTEXT_POINTS), persistent=False)
        self.register_buffer('side', torch.tensor((-1., 1.)), persistent=False)

    def boundary_features(self, observed, anchor, base, edit, frame, sigma):
        restored = base + edit
        aligned = tuple(oriented_edges(wave.unflatten(-1, (-1, CHIRP_POINTS)) * frame.conj() / sigma)
                        for wave in (observed - restored, anchor - restored, restored, edit))
        innovation, _, signal, _ = aligned
        neighbors = (adjacent_edges(innovation), adjacent_edges(signal)) if self.paired else (
            torch.zeros_like(innovation), torch.zeros_like(signal))
        iq = torch.stack((*aligned, *neighbors), dim=-2)
        side = self.side.reshape(1, 1, 2, 1).expand_as(innovation.real)
        distance = self.position.expand_as(side)
        chirp = torch.arange(side.shape[1], device=side.device)
        present = torch.stack((chirp > 0, chirp + 1 < len(chirp)), dim=-1).to(side.dtype)
        visibility = present[None, :, :, None].expand_as(side)
        hints = torch.stack((side, distance, visibility), dim=-2)
        return torch.cat((iq.real.asinh(), iq.imag.asinh(), hints), dim=-2)

    def details(self, observed, anchor, base, old, radius, active):
        with torch.no_grad():
            origin = self.baseline(observed, anchor, base, old, radius, active)
            frame, sigma = carrier_frame(observed, base, self.baseline.baseline.chirp)
            features = self.boundary_features(observed, anchor, base, origin, frame, sigma)
        hidden = F.silu(self.stem(features.flatten(0, 2)))
        for layer in self.layers:
            hidden = hidden + .5 * F.silu(layer(hidden))
        real, imag = self.output(hidden)[..., :EDGE_SPAN].unbind(dim=1)
        edit = (torch.complex(real, imag) * self.taper).unflatten(0, features.shape[:3])
        leading, trailing = edit.unbind(dim=2)
        center = leading.new_zeros((*leading.shape[:-1], CHIRP_POINTS - 2 * EDGE_SPAN))
        native = (torch.cat((leading, center, trailing.flip(-1)), dim=-1) * frame * sigma).flatten(-2)
        return DirectionReadout(realize_edit(origin + native, base, old, radius, active), origin)

    def forward(self, observed, anchor, base, old, radius, active):
        return self.details(observed, anchor, base, old, radius, active).edit


def boundary_loss(aperture, readout, teacher, active):
    wanted = aperture.aperture(teacher - readout.baseline)[..., CENTER:].unflatten(-1, (2, EDGE))
    error = aperture.aperture(readout.edit - teacher)[..., CENTER:].unflatten(-1, (2, EDGE))
    scale = wanted.abs().square().mean(-1).clamp_min(1e-5)
    loss = (error.abs().square().mean(-1) / scale).log1p().mean(dim=(1, 2))
    return .25 * (loss * active).sum() / active.sum().clamp_min(1)
