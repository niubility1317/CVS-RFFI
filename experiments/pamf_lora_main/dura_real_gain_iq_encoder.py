"""Source-IQ-only packet encoder for paired-view contrastive supervision."""

import torch
from torch import nn
from torch.nn import functional as F


class IQPacketEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(2, 32, 7, padding=3), nn.GELU(),
                                 nn.Conv1d(32, 64, 5, stride=2, padding=2), nn.GELU(),
                                 nn.Conv1d(64, 128, 5, stride=2, padding=2), nn.GELU(),
                                 nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(128, 64))

    def forward(self, x):
        return F.normalize(self.net(torch.view_as_real(x).transpose(1, 2)), dim=-1)


def embedding_pair_loss(encoder, output, clean):
    target = encoder(clean)
    estimate = encoder(output)
    return F.cross_entropy(estimate @ target.T / .1, torch.arange(len(output), device=output.device))
