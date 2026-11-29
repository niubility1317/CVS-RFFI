"""A bounded learned real gain along a frozen recovery's spectral phase."""

import torch
from torch import nn


class LearnedRadialGain(nn.Module):
    def __init__(self, width):
        super().__init__()
        if width not in (32, 1024):
            raise ValueError('Expected registered WiSig or LoRa frequency width')
        self.width = width
        self.net = nn.Sequential(
            nn.Conv1d(7, 32, 5, padding=2, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(32, 32, 5, padding=2, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(32, 1, 3, padding=1, padding_mode='circular'))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, observed, anchor, physical):
        if (observed.ndim != 2 or observed.shape != anchor.shape or anchor.shape != physical.shape or
                observed.shape[-1] != 8 * self.width):
            raise ValueError('Expected matching complete complex packets')
        y, a, p = (torch.fft.fft(x.reshape(-1, 8, self.width), dim=-1, norm='ortho')
                   for x in (observed, anchor, physical))
        scale = y.abs().square().mean((1, 2), keepdim=True).clamp_min(1e-8)
        radial = ((p * a.conj()).real / (a.abs().square() + 1e-12)).clamp(0., 2.)
        relative = p * a.conj() / (p.abs() * a.abs() + 1e-8)
        features = torch.stack((torch.log1p(y.abs().square() / scale),
                                torch.log1p(a.abs().square() / scale),
                                torch.log1p(p.abs().square() / scale),
                                torch.log1p((a-p).abs().square() / scale),
                                relative.real, relative.imag, radial - 1.), dim=2)
        logits = self.net(features.flatten(0, 1)).reshape_as(radial)
        gain = 1. + .25 * torch.tanh(logits) * (radial - 1.)
        result = torch.fft.ifft(a * gain, dim=-1, norm='ortho').reshape_as(anchor)
        return result, gain
