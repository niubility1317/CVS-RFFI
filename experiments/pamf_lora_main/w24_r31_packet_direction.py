"""Context for W24 directions across time windows and LoRa preamble chirps."""

import torch
from torch import nn

from .w24_r31_aperture_complement import TILE, W24


ARMS = ('packet_local', 'packet_joint')
CHIRPS = 8
CONTEXT_CHANNELS = 6
WIDTH = 32


class PacketContext(nn.Module):
    def __init__(self, channels=11):
        super().__init__()
        self.cross_chirp = False
        self.encode = nn.Linear(channels * TILE, WIDTH)
        windows = W24 // TILE
        self.window_position = nn.Parameter(.02 * torch.randn(1, 1, windows, WIDTH))
        self.chirp_position = nn.Parameter(.02 * torch.randn(1, CHIRPS, 1, WIDTH))
        self.normalize = nn.LayerNorm(WIDTH)
        self.attention = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.decode = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, CONTEXT_CHANNELS))
        chirp = torch.arange(CHIRPS).repeat_interleave(windows)
        self.register_buffer('separate_chirps', chirp[:, None] != chirp[None], persistent=False)

    def forward(self, features):
        samples = features.unflatten(-1, (-1, TILE)).transpose(-2, -3).flatten(-2)
        windows = self.encode(samples) + self.window_position + self.chirp_position
        tokens = windows.flatten(1, 2)
        normalized = self.normalize(tokens)
        mask = None if self.cross_chirp else self.separate_chirps
        context, _ = self.attention(normalized, normalized, normalized, attn_mask=mask, need_weights=False)
        decoded = self.decode(tokens + context).unflatten(1, windows.shape[1:3])
        return decoded.transpose(-2, -1).repeat_interleave(TILE, dim=-1)
