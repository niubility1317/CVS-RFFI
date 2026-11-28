"""Packet-global, relative-phase-aware real mixture of physical restorers."""

import torch
from torch import nn


class GlobalFrequencyMix(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Conv1d(6, 64, 7, padding=3), nn.GELU(),
                                   nn.Conv1d(64, 64, 7, padding=6, dilation=2), nn.GELU(),
                                   nn.Conv1d(64, 64, 7, padding=12, dilation=4), nn.GELU())
        self.net = nn.Sequential(nn.Conv1d(128, 64, 1), nn.GELU(), nn.Conv1d(64, 1, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, received, dura, r17):
        y, a, b = (torch.fft.fft(x, norm='ortho') for x in (received, dura, r17))
        rel = a.conj()*b / (a.abs()*b.abs() + 1e-8)
        features = torch.stack((y.abs().log1p(), a.abs().log1p(), b.abs().log1p(),
                                (a-b).abs().log1p(), rel.real, rel.imag), dim=1)
        local = self.local(features)
        global_context = local.mean(-1, keepdim=True).expand_as(local)
        weight = self.net(torch.cat((local, global_context), dim=1)).squeeze(1).sigmoid()
        return torch.fft.ifft(weight*a + (1-weight)*b, norm='ortho'), weight
