"""Source-trained class-aware packet gate using current branch predictions."""

import torch
from torch import nn


def class_gate_features(base_logits, parent_logits, base, parent):
    if base_logits.shape != parent_logits.shape or base_logits.ndim != 2 or base_logits.shape[-1] != 10:
        raise ValueError('Expected paired ten-class frozen-reader logits')
    delta = (parent-base).abs().square().mean(-1)
    scale = base.abs().square().mean(-1).clamp_min(1e-8)
    return torch.cat((base_logits.softmax(-1), parent_logits.softmax(-1),
                      torch.log1p(delta/scale)[:, None]), dim=-1)


class ClassAwareGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(21, 64), nn.GELU(), nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, features):
        return self.net(features).squeeze(-1)
