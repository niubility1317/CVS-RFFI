"""Predict physical noise corrections in signed local LoRa coordinates."""

import torch
from torch import nn

from .w24_r31_local_signature import LAGS, TILE, signature_rows


DIRECT_ARM = 'native_signed_noise_coordinates'
SPLIT_ARM = 'native_signed_noise_redraw'
COORDINATE_ARMS = {
    DIRECT_ARM: '20261209-phase1-lora-dura-r31-signed-noise-coordinates-s2026120773-r01',
    SPLIT_ARM: '20261209-phase1-lora-dura-r31-signed-noise-redraw-s2026120773-r01',
}
COORDINATE_GPUS = {DIRECT_ARM: [3], SPLIT_ARM: [4]}
DRAW_COUNT = 3
COORDINATES = 6 + 2 * len(LAGS)
WIDTH = 64


class SignedNoiseCoordinates(nn.Module):
    """Share contextual evidence across chirps and emit two signed RF fields."""

    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(5 * COORDINATES + 3, WIDTH), nn.SiLU())
        self.tiles = nn.Sequential(nn.Conv1d(WIDTH, WIDTH, 3, padding=1), nn.SiLU(),
                                   nn.Conv1d(WIDTH, WIDTH, 3, dilation=2, padding=2))
        self.normalize = nn.LayerNorm(WIDTH)
        self.chirps = nn.MultiheadAttention(WIDTH, num_heads=4, batch_first=True)
        self.stable = nn.Linear(WIDTH, COORDINATES)
        self.private_context = nn.Sequential(nn.Linear(2 * WIDTH, WIDTH), nn.SiLU())
        self.private = nn.Linear(WIDTH, COORDINATES)
        for layer in (self.stable, self.private):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def native_parts(self, inputs, nominal, origin, start):
        observed, anchor, base, _, _, _ = inputs
        recovered = base + start.legacy
        rows = signature_rows(recovered, start.carrier, delayed=True)
        rows = rows / rows.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        packet, chirps, tiles, _, _ = rows.shape
        sigma = start.sigma.reshape(packet, 1, 1, 1)
        waveform = (observed - recovered, start.first, anchor - recovered, start.legacy, nominal - origin)
        values = tuple(wave.reshape(packet, chirps, tiles, TILE) / sigma for wave in waveform)
        signed = tuple((rows.conj() * value.unsqueeze(-2)).real.sum(-1) * TILE ** -.5 for value in values)
        level = sigma.log().expand(packet, chirps, tiles, 1)
        position = torch.linspace(-1., 1., tiles, device=base.device).view(1, 1, tiles, 1).expand_as(level)
        innovation = values[0].abs().square().mean(-1, keepdim=True).log1p()
        local = self.local(torch.cat((*signed, level, position, innovation), dim=-1))
        neighborhood = self.tiles(local.flatten(0, 1).transpose(1, 2)).transpose(1, 2).reshape_as(local)
        context = self.normalize(local + neighborhood).transpose(1, 2).flatten(0, 1)
        repeated, _ = self.chirps(context, context, context, need_weights=False)
        shared = repeated.reshape(packet, tiles, chirps, WIDTH).transpose(1, 2)
        stable = self.stable(shared + neighborhood)
        private = self.private(self.private_context(torch.cat((local, shared), dim=-1)))
        return tuple(((rows * coeff.tanh().unsqueeze(-1)).sum(-2) * sigma * TILE ** .5).flatten(1)
                     for coeff in (stable, private))

    def native_delta(self, inputs, nominal, origin, start):
        stable, private = self.native_parts(inputs, nominal, origin, start)
        return stable + private


def sibling_components(space, target, scale, active):
    """Use two other draws to label the stable field in each current frame."""
    physical = (target * scale).unflatten(0, (-1, DRAW_COUNT))
    others = physical.roll(1, 1) + physical.roll(2, 1)
    mean = others.flatten(0, 1) / (scale * (DRAW_COUNT - 1))
    stable = space.project(mean)
    all_active = active.unflatten(0, (-1, DRAW_COUNT)).all(1).repeat_interleave(DRAW_COUNT)
    return stable, target - stable, all_active
