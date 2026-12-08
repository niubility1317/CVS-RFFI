"""Learn signed within-chirp directions that augment a frozen joint LoRa estimate."""

from typing import NamedTuple

import torch
from torch import nn

from .w24_observation_residual import CHIRP_POINTS
from .w24_r31_joint import (
    AxialPacketLayer, BAND_WIDTHS, EDGE_SPAN, NativeJointRestoration, TILE_POINTS, band_power,
    coefficient_tiles, innovation_fields, signal_tiles,
)
from .w24_r31_native_transfer import realize_edit


REGIONAL_ARMS = {'native_regional_direction': False, 'native_regional_direction_balanced': True}
LOCAL_ARMS = {'native_local_direction_bank': False, 'native_local_direction_free': True,
              **dict.fromkeys(REGIONAL_ARMS, False)}
LOCAL_OBJECTIVE = 'r149_native_local_complex_direction_v1'
LOCAL_METRICS = ('local_parent_w24_mse', 'local_increment_alignment', 'local_increment_rms')


class DirectionReadout(NamedTuple):
    edit: torch.Tensor
    baseline: torch.Tensor


class LocalDirectionTransfer(nn.Module):
    """Use a native complex filter with a matched free-direction variant."""

    def __init__(self, *, free, regional=False):
        super().__init__()
        width = 64
        self.baseline = NativeJointRestoration(calibrated=True).eval().requires_grad_(False)
        self.stem = nn.Linear(6 * TILE_POINTS, width)
        self.context = AxialPacketLayer(width)
        self.position = nn.Parameter(torch.zeros(CHIRP_POINTS // TILE_POINTS, width))
        self.pool = nn.Linear(width, 1)
        self.gain = nn.Linear(width, 2 * 4 * len(BAND_WIDTHS))
        nn.init.normal_(self.gain.weight, std=.003)
        nn.init.zeros_(self.gain.bias)
        self.free = nn.Linear(width, 2 * TILE_POINTS) if free else None
        if self.free is not None:
            nn.init.zeros_(self.free.weight)
            nn.init.zeros_(self.free.bias)
        self.regional_gain = nn.ModuleList(nn.Linear(width, self.gain.out_features) for _ in range(2)) if regional else None
        if self.regional_gain is not None:
            for layer in self.regional_gain:
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
        self.register_buffer('band_widths', torch.tensor(BAND_WIDTHS), persistent=False)
        starts = torch.arange(0, CHIRP_POINTS, TILE_POINTS)
        self.register_buffer('edge_tiles', (starts < EDGE_SPAN) | (starts >= CHIRP_POINTS - EDGE_SPAN), persistent=False)

    def apply_gain(self, values, basis, rms):
        quadratures = values.unflatten(-1, (2, 4, len(BAND_WIDTHS)))
        gain = torch.complex(*quadratures.unbind(-3))
        gain = (gain / rms).repeat_interleave(self.band_widths, dim=-1, output_size=TILE_POINTS)
        return (basis * gain.unsqueeze(-2)).sum(dim=2)

    def details(self, observed, anchor, base, old, radius, active):
        with torch.no_grad():
            frozen = self.baseline.details(observed, anchor, base, old, radius, active)
        frame = frozen.frame
        realized = frozen.edit.unflatten(-1, (-1, CHIRP_POINTS)) * frame.conj() / frozen.sigma
        features = torch.cat((frozen.observed, frozen.prior, coefficient_tiles(realized)), dim=-1)
        local = self.stem(torch.cat((features.real.asinh(), features.imag.asinh()), dim=-1))
        context = self.context(local + self.position)
        logits = self.pool(context)
        pooled = (context * logits.softmax(dim=-2)).sum(dim=-2)
        delta = signal_tiles(frozen.observed - frozen.prior)
        basis = coefficient_tiles(torch.stack(innovation_fields(delta), dim=2))
        rms = band_power(basis).mean(dim=-2).clamp_min(.0625).sqrt()
        update = self.apply_gain(self.gain(pooled), basis, rms)
        if self.regional_gain is not None:
            for layer, mask in zip(self.regional_gain, (self.edge_tiles, ~self.edge_tiles), strict=True):
                weights = logits.masked_fill(~mask[:, None], -torch.inf).softmax(dim=-2)
                region = (context * weights).sum(dim=-2)
                update = update + self.apply_gain(layer(region), basis, rms) * mask[:, None]
        if self.free is not None:
            update = update + torch.complex(*self.free(context).chunk(2, dim=-1))
        native = (signal_tiles(update) * frame * frozen.sigma).flatten(-2)
        return DirectionReadout(realize_edit(frozen.edit + native, base, old, radius, active), frozen.edit)

    def forward(self, observed, anchor, base, old, radius, active):
        return self.details(observed, anchor, base, old, radius, active).edit


def local_direction_loss(readout, teacher, active, *, balanced=False):
    target = (teacher - readout.baseline).unflatten(-1, (-1, CHIRP_POINTS))
    error = (readout.edit - teacher).unflatten(-1, (-1, CHIRP_POINTS))

    def measure(delta, reference):
        scale = reference.abs().square().mean(-1).clamp_min(1e-5)
        return (delta.abs().square().mean(-1) / scale).log1p().mean(-1)

    if balanced:
        def edge_and_interior(wave):
            edge = torch.cat((wave[..., :EDGE_SPAN], wave[..., -EDGE_SPAN:]), dim=-1)
            return edge, wave[..., EDGE_SPAN:-EDGE_SPAN]

        losses = .5 * sum(measure(*pair) for pair in zip(edge_and_interior(error), edge_and_interior(target), strict=True))
    else:
        losses = measure(error, target)
    return .20 * (losses * active).sum() / active.sum().clamp_min(1)
