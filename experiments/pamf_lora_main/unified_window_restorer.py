"""Fuse short-time real gain with a local phase and delay correction."""

import math

import torch
from torch import nn
from torch.nn import functional as F


WINDOW = 128
HOP = WINDOW // 2
GAIN_BOUND = .5
PHASE_BOUND = math.pi / 6


def coherence(left, right):
    cross = left * right.conj()
    norm = ((left.abs().square() + 1.e-4) * (right.abs().square() + 1.e-4)).sqrt()
    return cross / norm


def window_spectrum(signal, window):
    frames = F.pad(signal, (HOP, HOP)).unfold(-1, WINDOW, HOP)
    return torch.fft.fft(frames * window, norm='ortho')


def overlap_spectrum(spectrum, window):
    frames = torch.fft.ifft(spectrum, norm='ortho') * window
    return (frames[:, :-1, HOP:] + frames[:, 1:, :HOP]).flatten(1)


def window_features(spectrum, frequency, hop_phase):
    power = spectrum.abs().square()
    energy = power.mean(-1, keepdim=True)
    adjacent = coherence(spectrum, spectrum.roll(1, dims=-1))
    previous = F.pad(spectrum[:, :-1], (0, 0, 1, 0))
    temporal = coherence(spectrum, previous) * hop_phase
    return torch.stack((
        power.log1p(), (power / (energy + 1.e-4)).log1p(), energy.log1p().expand_as(power),
        adjacent.real, adjacent.imag, temporal.real, temporal.imag, frequency.expand_as(power),
    ), dim=1)


class UnifiedWindowRestorer(nn.Module):
    """Predict a time-frequency gain and a phase response affine in each window."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(8, 16, (3, 5), padding=(1, 2)),
            nn.SiLU(),
            nn.Conv2d(16, 16, (3, 5), padding=(1, 2)),
            nn.SiLU(),
        )
        self.gain = nn.Conv2d(16, 1, 1)
        self.phase = nn.Conv1d(16, 2, 3, padding=1)
        self.register_buffer('window', torch.hann_window(WINDOW).sqrt())
        self.register_buffer('frequency', 2 * torch.fft.fftfreq(WINDOW))
        self.register_buffer('hop_phase', 1 - 2 * (torch.arange(WINDOW) % 2))
        for output in (self.gain, self.phase):
            nn.init.zeros_(output.weight)
            nn.init.zeros_(output.bias)

    def response(self, spectrum):
        hidden = self.encoder(window_features(spectrum, self.frequency, self.hop_phase))
        gain = 1 + GAIN_BOUND * self.gain(hidden).squeeze(1).tanh()
        phase = PHASE_BOUND * self.phase(hidden.mean(-1)).tanh()
        angle = phase[:, 0, :, None] + phase[:, 1, :, None] * self.frequency
        return gain, torch.polar(torch.ones_like(angle), angle)

    def overlap(self, spectrum):
        return overlap_spectrum(spectrum, self.window)

    def forward(self, received, *, return_branches=False):
        if (received.ndim != 2 or not received.shape[0] or received.shape[-1] not in (256, 8192)
                or not received.is_complex()):
            raise ValueError('Expected a nonempty batch of complex 256- or 8192-sample packets')
        scale = received.abs().square().mean(-1, keepdim=True).clamp_min(1.e-12).sqrt()
        normalized = received / scale
        spectrum = window_spectrum(normalized, self.window)
        gain, rotation = self.response(spectrum)
        fused = received + scale * self.overlap(spectrum * (gain * rotation - 1))
        if return_branches:
            amplitude = received + scale * self.overlap(spectrum * (gain - 1))
            phase = received + scale * self.overlap(spectrum * (rotation - 1))
            return fused, amplitude, phase
        return fused
