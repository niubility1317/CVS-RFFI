"""Three independent, bounded corrections around a fixed native recovery."""

import torch
from torch import nn

from experiments.pamf_lora_main.unified_crossband_spectral import (
    ComplexPointwise, activate, adjacent_bins, adjacent_frames, spectral_context,
)
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_overlap_spectral import WINDOW, overlap


# The three individually limited edits sum to at most .12 of the reference RMS.
CAPS = (.02, .05, .05)


class NeighbourCorrection(nn.Module):
    def __init__(self, neighbours, width):
        super().__init__()
        self.mix = ComplexPointwise(neighbours * width, width)
        self.output = ComplexPointwise(width, 1, zero=True)

    def forward(self, neighbours):
        return self.output(activate(self.mix(torch.cat(neighbours, dim=1)))).squeeze(1)


class SeparateSpectralFusion(nn.Module):
    """Overlap and add each axis separately before a bounded waveform sum."""

    def __init__(self):
        super().__init__()
        self.register_buffer('window', torch.hann_window(WINDOW, periodic=True).sqrt(), persistent=False)
        self.register_buffer('caps', torch.tensor(CAPS).view(1, 3, 1), persistent=False)
        width = 16
        self.input = ComplexPointwise(3, width)
        self.point = ComplexPointwise(width, 1, zero=True)
        self.time = NeighbourCorrection(2, width)
        self.frequency = NeighbourCorrection(4, width)

    def corrections(self, received, reference, alternate):
        scale, demodulation, values = spectral_context(received, reference, alternate, self.window)
        hidden = activate(self.input(values))
        spectra = torch.stack((self.point(hidden).squeeze(1), self.time(adjacent_frames(hidden)),
                               self.frequency(adjacent_bins(hidden))), dim=1)
        frames = torch.fft.ifft((spectra * demodulation).flatten(0, 1), norm='ortho')
        waveform = overlap(frames, self.window).unflatten(0, (len(received), 3))
        limited = waveform * (self.caps / rms(waveform)).clamp_max(1.)
        return limited * scale[:, None]

    def readouts(self, received, reference, alternate):
        point, time, frequency = self.corrections(received, reference, alternate).unbind(1)
        neighbours = time + frequency
        return reference + neighbours, reference + (point + neighbours)

    @staticmethod
    def combine(reference, corrections, active=(True, True, True)):
        point, time, frequency = (part if enabled else 0 for part, enabled in
                                  zip(corrections.unbind(1), active, strict=True))
        return reference + (point + (time + frequency))

    def forward(self, received, reference, alternate, *, active=(True, True, True)):
        return self.combine(reference, self.corrections(received, reference, alternate), active)
