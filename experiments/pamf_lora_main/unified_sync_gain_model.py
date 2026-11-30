"""Receive-only synchronization followed by bounded positive spectral gain."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_lora_main.unified_window_restorer import (
    GAIN_BOUND, WINDOW, coherence, overlap_spectrum, window_spectrum,
)


MAX_SHIFT = 32
MAX_CYCLES = 8
TIMING_CONFIDENCE = .80
PHASE_CONFIDENCE = .70


def advance(signal, offset, *, keep=None):
    """Advance the native sample grid, keeping a caller-supplied edge fallback."""
    positions = torch.arange(signal.shape[-1], device=signal.device) + offset[:, None]
    valid = (positions >= 0) & (positions < signal.shape[-1])
    moved = signal.gather(-1, positions.clamp(0, signal.shape[-1] - 1))
    return torch.where(valid, moved, 0 if keep is None else keep)


def undo_ramp(signal, cycles, phase):
    time = torch.arange(signal.shape[-1], device=signal.device, dtype=signal.real.dtype)
    angle = -2 * math.pi * cycles[:, None] * time / signal.shape[-1] - phase[:, None]
    return signal * torch.polar(torch.ones_like(angle), angle)


def decode_discrete(logits, radius):
    posterior, index = logits.softmax(-1).max(-1)
    return torch.where(posterior >= TIMING_CONFIDENCE, index - radius, 0)


class IQSynchronizer(nn.Module):
    """Estimate timing, carrier slope, and a confidence-weighted phase vector."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(7, 24, 7, stride=2, padding=3),
            nn.SiLU(),
            nn.Conv1d(24, 32, 5, stride=2, padding=2),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(8),
            nn.Flatten(),
            nn.Linear(32 * 8, 64),
            nn.SiLU(),
        )
        self.timing = nn.Linear(64, 2 * MAX_SHIFT + 1)
        self.ramp = nn.Linear(64, 2 * MAX_CYCLES + 1)
        self.phase = nn.Linear(64, 2)
        for head in (self.timing, self.ramp, self.phase):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        with torch.no_grad():
            self.phase.bias[0] = 1.

    def encode(self, received):
        scale = received.abs().square().mean(-1, keepdim=True).clamp_min(1.e-12).sqrt()
        normalized = received / scale
        features = [normalized.real, normalized.imag, normalized.abs().log1p()]
        for lag in (4, 16):
            correlation = F.pad(coherence(normalized[:, lag:], normalized[:, :-lag]), (lag, 0))
            features.extend((correlation.real, correlation.imag))
        return self.encoder(torch.stack(features, dim=1))

    def forward(self, received):
        hidden = self.encode(received)
        return self.timing(hidden), self.ramp(hidden), self.phase(hidden)

    @staticmethod
    def decode(timing, ramp, phase):
        shift = decode_discrete(timing, MAX_SHIFT)
        cycles = decode_discrete(ramp, MAX_CYCLES)
        phasor = torch.complex(phase[..., 0], phase[..., 1])
        confidence = phasor.abs()
        strength = ((confidence - PHASE_CONFIDENCE) / (1 - PHASE_CONFIDENCE)).clamp(0, 1)
        return shift, cycles, phasor.angle() * strength

    def correct(self, received):
        shift, cycles, phase = self.decode(*self(received))
        return advance(undo_ramp(received, cycles, phase), shift, keep=received)


class UnifiedSyncGainRestorer(nn.Module):
    """Share one receive-only time/phase path and one positive gain path."""

    def __init__(self):
        super().__init__()
        self.sync = IQSynchronizer()
        self.gain = nn.Sequential(
            nn.Conv2d(6, 16, (3, 5), padding=(1, 2)),
            nn.SiLU(),
            nn.Conv2d(16, 16, (3, 5), padding=(1, 2)),
            nn.SiLU(),
            nn.Conv2d(16, 1, 1),
        )
        nn.init.zeros_(self.gain[-1].weight)
        nn.init.zeros_(self.gain[-1].bias)
        self.register_buffer('window', torch.hann_window(WINDOW).sqrt())

    def apply_gain(self, received, corrected, *, separate=False):
        scale = received.abs().square().mean(-1, keepdim=True).clamp_min(1.e-12).sqrt()
        native = window_spectrum(received / scale, self.window)
        aligned = window_spectrum(corrected / scale, self.window)
        raw_power, aligned_power = native.abs().square(), aligned.abs().square()
        relative_phase = coherence(aligned, aligned.roll(1, dims=-1))
        features = torch.stack((
            raw_power.log1p(), aligned_power.log1p(), (aligned - native).abs().square().log1p(),
            (aligned_power / (aligned_power.mean(-1, keepdim=True) + 1.e-4)).log1p(),
            relative_phase.real, relative_phase.imag,
        ), dim=1)
        adjustment = GAIN_BOUND * self.gain(features).squeeze(1).tanh()
        fused = corrected + scale * overlap_spectrum(adjustment * aligned, self.window)
        if separate:
            gain_only = received + scale * overlap_spectrum(adjustment * native, self.window)
            return fused, gain_only, corrected
        return fused

    def forward(self, received, *, return_branches=False):
        if (received.ndim != 2 or not received.shape[0] or received.shape[-1] not in (256, 8192)
                or not received.is_complex()):
            raise ValueError('Expected a nonempty batch of complex 256- or 8192-sample packets')
        return self.apply_gain(received, self.sync.correct(received), separate=return_branches)
