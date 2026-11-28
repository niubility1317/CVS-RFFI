"""Packet-only physical features for mixing two frozen recovered signals."""

import torch
from torch import nn


class PhysicalPacketGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(8, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, observed, dura, r17, action):
        if observed.ndim != 2 or observed.shape != dura.shape or observed.shape != r17.shape:
            raise ValueError('Expected matching complete complex packets')
        scale = observed.abs().square().mean(-1).clamp_min(1e-8)
        d_power = dura.abs().square().mean(-1).clamp_min(1e-8)
        r_power = r17.abs().square().mean(-1).clamp_min(1e-8)
        coherence = (dura.conj() * r17).mean(-1) / (d_power * r_power).sqrt()
        positive = torch.stack((d_power / scale, r_power / scale,
            (dura-r17).abs().square().mean(-1) / scale,
            (action(dura)-observed).abs().square().mean(-1) / scale,
            (action(r17)-observed).abs().square().mean(-1) / scale,
            (dura-observed).abs().square().mean(-1) / scale), dim=-1).log1p()
        features = torch.cat((positive, coherence.real[:, None], coherence.imag[:, None]), dim=-1)
        weight = self.net(features).sigmoid()
        return (1-weight) * dura + weight * r17, weight
