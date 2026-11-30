"""Common receive synchronization and native waveform residual restoration."""

from typing import NamedTuple

import torch
from torch import nn

from experiments.pamf_lora_main.unified_replica_coherence_model import receive_phase
from experiments.pamf_lora_main.unified_sync_gain_model import (
    MAX_CYCLES, MAX_SHIFT, PHASE_CONFIDENCE, IQSynchronizer, advance, decode_discrete, undo_ramp,
)
from experiments.pamf_lora_main.unified_window_restorer import (
    WINDOW, coherence, overlap_spectrum, window_spectrum,
)
from experiments.pamf_restoration.models import UNet, complex_iq, pair, zero_output


MAX_RESIDUAL_RMS = 1.25


class RepairBasis(NamedTuple):
    received: torch.Tensor
    aligned: torch.Tensor
    rotation: torch.Tensor
    scale: torch.Tensor


class NativeResidual(nn.Module):
    """Estimate a time-domain correction, followed by real gain on its spectral innovation."""

    def __init__(self):
        super().__init__()
        self.waveform = UNet(incoming=6, width=24, residual=False)
        self.gain = nn.Sequential(
            nn.Conv2d(6, 16, (3, 5), padding=(1, 2)), nn.SiLU(),
            nn.Conv2d(16, 16, (3, 5), padding=(1, 2)), nn.SiLU(),
            zero_output(nn.Conv2d(16, 1, 1)),
        )
        self.register_buffer('window', torch.hann_window(WINDOW).sqrt())
        self.register_buffer('frequency', 2 * torch.fft.fftfreq(WINDOW))

    @staticmethod
    def bound(edit):
        dose = edit.abs().square().mean(-1, keepdim=True).clamp_min(1.e-12).sqrt()
        return edit * (MAX_RESIDUAL_RMS / dose).clamp(max=1)

    def forward(self, basis):
        raw, aligned, rotation, scale = basis
        y = aligned * rotation.conj() / scale
        old = raw * rotation.conj() / scale
        features = torch.stack((y.real, y.imag, old.real, old.imag, y.abs().log1p(), (y-old).abs().log1p()), dim=1)
        change = self.bound(complex_iq(self.waveform(features)))
        coarse = y + change
        observed = window_spectrum(y, self.window)
        repaired = window_spectrum(coarse, self.window)
        difference = observed - repaired
        relation = coherence(repaired, observed)
        statistics = torch.stack((observed.abs().square().log1p(), repaired.abs().square().log1p(),
                                  difference.abs().square().log1p(), relation.real, relation.imag,
                                  self.frequency.expand_as(observed.real)), dim=1)
        gain = .5 * self.gain(statistics).squeeze(1).tanh()
        spectral = overlap_spectrum(gain * difference, self.window)
        fused = self.bound(change + spectral)
        return aligned + scale * rotation * fused, aligned + scale * rotation * change


class UnifiedPhysicalCascade(nn.Module):
    """One shared model class for native 256- or 8192-sample complex receive packets."""

    def __init__(self):
        super().__init__()
        self.sync = IQSynchronizer()
        self.residual = NativeResidual()

    def synchronize(self, received):
        if received.ndim != 2 or not len(received) or received.shape[1] not in (256, 8192) or not received.is_complex():
            raise ValueError('Expected nonempty native complex IQ')
        timing, ramp, phase = self.sync(received)
        delay = decode_discrete(timing, MAX_SHIFT)
        cycles = decode_discrete(ramp, MAX_CYCLES)
        angle = torch.atan2(phase[:, 1], phase[:, 0])
        angle = torch.where(phase.norm(dim=1) >= PHASE_CONFIDENCE, angle, 0.)
        aligned = advance(undo_ramp(received, cycles, angle), delay, keep=received)
        return aligned, delay, cycles, angle

    def prepare(self, received):
        aligned, delay, cycles, angle = self.synchronize(received)
        rotation, _ = receive_phase(aligned)
        scale = received.abs().square().mean(-1, keepdim=True).clamp_min(1.e-12).sqrt()
        return RepairBasis(received, aligned, rotation, scale), (delay, cycles, angle)

    def forward(self, received, *, return_parts=False):
        paired = not received.is_complex()
        if paired:
            if received.ndim != 3 or received.shape[1:] != (2, 256) or received.dtype != torch.float32:
                raise ValueError('Expected the WiSig FP32 I/Q layout [B, 2, 256]')
            received = complex_iq(received)
        elif received.dtype != torch.complex64:
            raise ValueError('Expected native complex64 receive IQ')
        basis, action = self.prepare(received)
        restored, coarse = self.residual(basis)
        outputs = (restored, basis.aligned, coarse)
        if paired:
            outputs = tuple(pair(signal) for signal in outputs)
        if return_parts:
            return (*outputs, action)
        return outputs[0]
