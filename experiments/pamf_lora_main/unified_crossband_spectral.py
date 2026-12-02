"""Shared additive short-time spectral reconstruction on either native IQ grid."""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_overlap_spectral import RMS_LIMIT, WINDOW, frame, overlap


class ComplexPointwise(nn.Module):
    """A complex-linear channel transform, equivariant to a global IQ rotation."""

    def __init__(self, inputs, outputs, *, zero=False):
        super().__init__()
        self.kernel = nn.Conv2d(inputs, 2 * outputs, 1, bias=False)
        if zero:
            nn.init.zeros_(self.kernel.weight)

    def forward(self, value):
        on_real, on_imag = self.kernel(torch.cat((value.real, value.imag), dim=0)).chunk(2, dim=0)
        rr, ir = on_real.chunk(2, dim=1)
        ri, ii = on_imag.chunk(2, dim=1)
        return torch.complex(rr - ii, ir + ri)


def activate(value):
    return value * torch.sigmoid(value.abs() - 1.)


def spectral_context(received, reference, alternate, window):
    scale = rms(reference)
    raw, strong, other = (torch.fft.fft(frame(value / scale, window), norm='ortho')
                          for value in (received, reference, alternate))
    # A half-window hop flips the phase of an unchanged odd bin between frames.
    time_parity = torch.arange(strong.shape[-2], device=strong.device).remainder(2)
    frequency_parity = torch.arange(WINDOW, device=strong.device).remainder(2)
    demodulation = (1 - 2 * time_parity[:, None] * frequency_parity).to(strong.real.dtype)
    spectrum = torch.stack((strong, raw - strong, other - strong), dim=1) * demodulation
    return scale, demodulation, spectrum


def adjacent_frames(hidden):
    return F.pad(hidden[:, :, :-1], (0, 0, 1, 0)), F.pad(hidden[:, :, 1:], (0, 0, 0, 1))


def adjacent_bins(hidden):
    return tuple(torch.roll(hidden, shifts=offset, dims=-1) for offset in (-4, -1, 1, 4))


class CrossBandSpectralFusion(nn.Module):
    """Synthesize an additive edit from the original IQ and both complete branches."""

    def __init__(self):
        super().__init__()
        self.register_buffer('window', torch.hann_window(WINDOW, periodic=True).sqrt(), persistent=False)
        width = 16
        self.input = ComplexPointwise(3, width)
        self.pointwise = ComplexPointwise(width, 1, zero=True)
        self.neighbours = ComplexPointwise(6 * width, width)
        self.adjacent = ComplexPointwise(width, 1, zero=True)

    def prepare(self, received, reference, alternate):
        scale, demodulation, spectrum = spectral_context(received, reference, alternate, self.window)
        return scale, demodulation, activate(self.input(spectrum))

    def contributions(self, received, reference, alternate):
        scale, demodulation, hidden = self.prepare(received, reference, alternate)
        point = self.pointwise(hidden).squeeze(1)
        adjacent = self.adjacent_spectrum(hidden, frames=True, bins=True)
        return scale, point * demodulation, adjacent * demodulation

    def adjacent_spectrum(self, hidden, *, frames, bins):
        time = adjacent_frames(hidden) if frames else (torch.zeros_like(hidden),) * 2
        frequency = adjacent_bins(hidden) if bins else (torch.zeros_like(hidden),) * 4
        neighbours = torch.cat((*time, *frequency), dim=1)
        return self.adjacent(activate(self.neighbours(neighbours))).squeeze(1)

    def directional_readouts(self, received, reference, alternate):
        scale, demodulation, hidden = self.prepare(received, reference, alternate)
        point = self.pointwise(hidden).squeeze(1)
        time = self.adjacent_spectrum(hidden, frames=True, bins=False)
        frequency = self.adjacent_spectrum(hidden, frames=False, bins=True)
        return tuple(self.apply_edit(reference, scale, (point + edit) * demodulation)
                     for edit in (time, frequency))

    def apply_edit(self, reference, scale, spectrum):
        edit = overlap(torch.fft.ifft(spectrum, norm='ortho'), self.window)
        edit = edit * (RMS_LIMIT / rms(edit)).clamp_max(1.)
        return reference + scale * edit

    def readouts(self, received, reference, alternate):
        scale, point, adjacent = self.contributions(received, reference, alternate)
        return self.apply_edit(reference, scale, point), self.apply_edit(reference, scale, point + adjacent)

    def forward(self, received, reference, alternate):
        scale, point, adjacent = self.contributions(received, reference, alternate)
        return self.apply_edit(reference, scale, point + adjacent)
