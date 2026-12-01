"""Bounded coarse real gain and fine complex corrections on the native IQ grid."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_lora_main.unified_window_restorer import (
    WINDOW, overlap_spectrum, window_features, window_spectrum,
)


BAND = 8
RMS_CAP = .03
COARSE_BOUND = .15
FINE_REAL_BOUND = .10
FINE_IMAG_BOUND = .27


class EditBasis(NamedTuple):
    received: torch.Tensor
    spectrum: torch.Tensor
    scale: torch.Tensor


class UnifiedComplexDirectionRestorer(nn.Module):
    """Use the same two spectral heads at both packet lengths."""

    def __init__(self, conditioning_channels=0):
        super().__init__()
        self.register_buffer('window', torch.hann_window(WINDOW).sqrt())
        self.register_buffer('frequency', 2 * torch.fft.fftfreq(WINDOW))
        self.register_buffer('hop_phase', 1 - 2 * (torch.arange(WINDOW) % 2))
        self.encoder = nn.Sequential(
            nn.Conv2d(9 + conditioning_channels, 16, (3, 5), padding=(1, 2)), nn.SiLU(),
            nn.Conv2d(16, 24, (3, 5), padding=(2, 2), dilation=(2, 1)), nn.SiLU(),
            nn.Conv2d(24, 24, (3, 3), padding=(4, 1), dilation=(4, 1)), nn.SiLU(),
        )
        self.coarse_head = nn.Conv2d(24, 1, 1)
        self.fine_head = nn.Conv2d(24, 2, 1)
        for head in (self.coarse_head, self.fine_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def analyse(self, iq):
        if iq.ndim != 2 or not len(iq) or iq.shape[-1] not in (256, 8192) or not iq.is_complex():
            raise ValueError('Expected nonempty native complex IQ')
        scale = iq.abs().square().mean(dim=1, keepdim=True).clamp_min(1.e-12).sqrt()
        return EditBasis(iq, window_spectrum(iq / scale, self.window), scale)

    def coefficients(self, spectrum, *conditioning):
        frames = torch.linspace(-1, 1, spectrum.shape[-2], device=spectrum.device, dtype=spectrum.real.dtype)
        features = torch.cat((window_features(spectrum, self.frequency, self.hop_phase),
                              frames[None, None, :, None].expand(len(spectrum), 1, -1, spectrum.shape[-1]),
                              *conditioning), dim=1)
        encoded = self.encoder(features)
        coarse = COARSE_BOUND * self.coarse_head(F.avg_pool2d(encoded, (1, BAND))).squeeze(1).tanh()
        real, imag = self.fine_head(encoded).tanh().unbind(1)
        fine = torch.complex(FINE_REAL_BOUND * real, FINE_IMAG_BOUND * imag)
        return coarse, fine

    def components(self, basis, coarse, fine):
        grouped = fine.real.unflatten(-1, (-1, BAND))
        centered = (grouped - grouped.mean(dim=-1, keepdim=True)).flatten(2)
        coarse = coarse.repeat_interleave(BAND, dim=-1)
        response = torch.stack((coarse.to(basis.spectrum.dtype), torch.complex(centered, fine.imag)), dim=1)
        spectrum = basis.spectrum[:, None] * response
        return overlap_spectrum(spectrum.flatten(0, 1), self.window).unflatten(0, (len(basis.received), 2))

    def edits_from_basis(self, basis, *conditioning):
        coarse, fine = self.coefficients(basis.spectrum, *conditioning)
        radial, finer = self.components(basis, coarse, fine).unbind(1)
        full = radial + finer
        radial_dose = radial.abs().square().mean(-1, keepdim=True).clamp_min(1.e-12).sqrt()
        full_dose = full.abs().square().mean(-1, keepdim=True).clamp_min(1.e-12).sqrt()
        radial = radial * (RMS_CAP / radial_dose).clamp(max=1)
        full = full * (RMS_CAP / full_dose).clamp(max=1)
        return basis.scale, radial, full

    def edits(self, iq):
        return self.edits_from_basis(self.analyse(iq))

    def forward(self, iq, *, return_radial=False):
        scale, radial, full = self.edits(iq)
        restored = iq + scale * full
        if return_radial:
            return restored, iq + scale * radial
        return restored
