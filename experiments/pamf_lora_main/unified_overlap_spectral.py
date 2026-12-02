"""Common overlapping short-time spectral residual for native complex packets."""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_restoration.models import zero_output


WINDOW = 64
HOP = WINDOW // 2
RMS_LIMIT = .12


def frame(signal, window):
    return F.pad(signal, (HOP, HOP)).unfold(-1, WINDOW, HOP) * window


def overlap(frames, window):
    weighted = frames * window
    return (weighted[:, :-1, HOP:] + weighted[:, 1:, :HOP]).flatten(1)


def correlation(left, right):
    norm = ((1. + left.abs().square()) * (1. + right.abs().square())).sqrt()
    return left * right.conj() / norm


class OverlapSpectralFusion(nn.Module):
    """Keep the strong waveform and estimate a bounded local complex filter."""

    def __init__(self):
        super().__init__()
        self.register_buffer('window', torch.hann_window(WINDOW, periodic=True).sqrt(), persistent=False)
        self.features = nn.Sequential(
            nn.Conv2d(9, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=(1, 2), dilation=(1, 2)), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=(1, 4), dilation=(1, 4)), nn.SiLU(),
        )
        self.output = zero_output(nn.Conv2d(48, 2, 1))

    def local_edits(self, received, reference, alternate):
        scale = rms(reference)
        raw, anchor, other = (torch.fft.fft(frame(x / scale, self.window), norm='ortho')
                              for x in (received, reference, alternate))
        magnitudes = tuple(x.abs().log1p() for x in (anchor, raw, other, raw-anchor, other-anchor))
        relations = tuple(correlation(anchor, x) for x in (raw, other))
        signals = torch.stack((*magnitudes, *(value for c in relations for value in (c.real, c.imag))), 1)
        hidden = self.features(signals)
        context = hidden.mean(-1, keepdim=True).expand_as(hidden)
        gain, quadrature = (.25*self.output(torch.cat((hidden, context), 1)).tanh()).unbind(1)
        return scale, anchor * gain, anchor * torch.complex(torch.zeros_like(quadrature), quadrature)

    def apply_edit(self, reference, scale, edit):
        correction = overlap(torch.fft.ifft(edit, norm='ortho'), self.window)
        correction = correction * (RMS_LIMIT / rms(correction)).clamp_max(1.)
        return reference + scale * correction

    def readouts(self, received, reference, alternate):
        scale, amplitude, phase = self.local_edits(received, reference, alternate)
        return self.apply_edit(reference, scale, amplitude), self.apply_edit(reference, scale, amplitude + phase)

    def forward(self, received, reference, alternate):
        scale, amplitude, phase = self.local_edits(received, reference, alternate)
        return self.apply_edit(reference, scale, amplitude + phase)
