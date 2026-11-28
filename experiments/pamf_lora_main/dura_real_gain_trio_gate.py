"""Source-trained current-packet gate over three frozen restorers."""

import torch
from torch import nn


def trio_features(logits, waves):
    if len(logits) != 3 or len(waves) != 3 or any(x.ndim != 2 or x.shape[-1] != 10 for x in logits):
        raise ValueError('Expected three ten-class probability inputs')
    scale = waves[0].abs().square().mean(-1).clamp_min(1e-8)
    differences = [torch.log1p((wave-waves[0]).abs().square().mean(-1)/scale)[:, None] for wave in waves[1:]]
    return torch.cat([x.softmax(-1) for x in logits] + differences, dim=-1)


class TrioGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 3))

    def forward(self, features):
        return self.net(features)
