"""Learn how strongly to apply local spectral and receive synchronization edits."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_lora_main.unified_routed_recovery_model import LocalSpectralInverse
from experiments.pamf_lora_main.unified_sync_gain_model import (
    MAX_CYCLES, MAX_SHIFT, IQSynchronizer, advance, decode_discrete, undo_ramp,
)
from experiments.pamf_lora_main.unified_window_restorer import coherence


PROFILE_LENGTH = 64


class RecoveryBasis(NamedTuple):
    received: torch.Tensor
    spectrum: torch.Tensor
    scale: torch.Tensor
    response: torch.Tensor
    delay: torch.Tensor
    cycles: torch.Tensor
    phase: torch.Tensor
    profile: torch.Tensor
    sync_state: torch.Tensor


def fractional_advance(signal, offset, keep):
    """Advance on the native grid, using only available adjacent IQ samples."""
    n = signal.shape[-1]
    pos = torch.arange(n, device=signal.device, dtype=signal.real.dtype) + offset[:, None]
    left = pos.floor()
    first = left.long().clamp(0, n - 1)
    second = (first + 1).clamp_max(n - 1)
    weight = pos - left
    predicted = signal.gather(1, first) * (1 - weight) + signal.gather(1, second) * weight
    return torch.where((pos >= 0) & (pos <= n - 1), predicted, keep)


class RecoveryStrength(nn.Module):
    """Read a temporal IQ edit profile, with a separate global synchronization dose."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(11, 24, 7, padding=3), nn.SiLU(),
            nn.Conv1d(24, 24, 5, padding=4, dilation=2), nn.SiLU(),
        )
        self.spectral = nn.Conv1d(24, 1, 1)
        self.sync = nn.Sequential(nn.Linear(24 * 8 + 70, 64), nn.SiLU(), nn.Linear(64, 2))
        for head in (self.spectral, self.sync[-1]):
            nn.init.zeros_(head.weight)
            nn.init.constant_(head.bias, -2.5)

    def forward(self, profile, sync_state):
        hidden = self.encoder(profile)
        summary = F.adaptive_avg_pool1d(hidden, 8).flatten(1)
        return self.spectral(hidden).sigmoid(), self.sync(torch.cat((summary, sync_state), dim=1)).sigmoid()


class UnifiedContinuousRestorer(nn.Module):
    """Common composition with native waveform input at both packet lengths."""

    def __init__(self):
        super().__init__()
        self.sync = IQSynchronizer()
        self.spectral = LocalSpectralInverse()
        self.strength = RecoveryStrength()

    def basis(self, received):
        if (received.ndim != 2 or not received.shape[0] or received.shape[-1] not in (256, 8192)
                or not received.is_complex()):
            raise ValueError('Expected a nonempty batch of complex 256- or 8192-sample packets')
        spectrum, scale = self.spectral.analyse(received)
        response = self.spectral.responses(spectrum)
        hidden = self.sync.encode(received)
        timing, ramp, vector = self.sync.timing(hidden), self.sync.ramp(hidden), self.sync.phase(hidden)
        delay, cycles = decode_discrete(timing, MAX_SHIFT), decode_discrete(ramp, MAX_CYCLES)
        phase = torch.atan2(vector[:, 1], vector[:, 0])
        spectral = self.spectral.synthesize(received, spectrum, scale, response)
        synced = advance(undo_ramp(received, cycles, phase), delay, keep=received)
        iq = received / scale
        relative_lag = F.pad(coherence(iq[:, 4:], iq[:, :-4]), (4, 0))
        signals = [iq.real, iq.imag, iq.abs().log1p(), relative_lag.real, relative_lag.imag]
        for edit in ((spectral - received) / scale, (synced - received) / scale):
            relative = edit * iq.conj()
            signals.extend((edit.abs().log1p(), relative.real, relative.imag))
        profile = F.adaptive_avg_pool1d(torch.stack(signals, dim=1), PROFILE_LENGTH)
        estimates = torch.stack((delay / MAX_SHIFT, cycles / MAX_CYCLES, vector[:, 0], vector[:, 1],
                                 timing.softmax(-1).amax(1), ramp.softmax(-1).amax(1)), dim=1)
        return RecoveryBasis(received, spectrum, scale, response, delay, cycles, phase,
                             profile, torch.cat((hidden, estimates), dim=1))

    def adjust_spectrum(self, basis, local):
        local = F.interpolate(local, size=basis.spectrum.shape[-2], mode='linear', align_corners=False).transpose(1, 2)
        magnitude = 1 + local * (basis.response.abs() - 1)
        response = torch.polar(magnitude, local * basis.response.angle())
        return self.spectral.synthesize(basis.received, basis.spectrum, basis.scale, response)

    def before_shift(self, basis, local, global_strength):
        spectral = self.adjust_spectrum(basis, local)
        timing, phase = global_strength.unbind(1)
        corrected = undo_ramp(spectral, timing * basis.cycles, phase * basis.phase)
        return corrected, timing * basis.delay

    def apply_strength(self, basis, local, global_strength):
        corrected, offset = self.before_shift(basis, local, global_strength)
        return fractional_advance(corrected, offset, basis.received)

    def forward(self, received):
        basis = self.basis(received)
        return self.apply_strength(basis, *self.strength(basis.profile, basis.sync_state))
