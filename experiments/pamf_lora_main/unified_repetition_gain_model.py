"""Use receive-only repetition differences to guide phase-preserving spectral gain."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_lora_main.unified_joint_clock_model import UnifiedJointClockRestorer
from experiments.pamf_lora_main.unified_replica_coherence_model import aligned_repetitions
from experiments.pamf_lora_main.unified_routed_recovery_model import BAND
from experiments.pamf_lora_main.unified_window_restorer import (
    HOP, WINDOW, overlap_spectrum, window_features, window_spectrum,
)


MAX_GAIN_EDIT = .35


class GainBasis(NamedTuple):
    anchor: torch.Tensor
    spectrum: torch.Tensor
    scale: torch.Tensor
    power: torch.Tensor
    features: torch.Tensor
    period: torch.Tensor


def repeat_difference_features(iq, window, signal_power):
    aligned, valid, quality, period = aligned_repetitions(iq)
    difference = (iq[:, None] - aligned) * valid * (2 ** -.5)
    spectrum = window_spectrum(difference.flatten(0, 1), window)
    power = spectrum.abs().square().unflatten(0, valid.shape[:2])
    support = F.pad(valid.float(), (HOP, HOP)).unfold(-1, WINDOW, HOP)
    fraction = (support * window.square()).sum(-1) / window.square().sum()
    coverage = fraction.sum(1)
    variance = power.sum(1) / coverage.clamp_min(.5)[:, :, None]
    variance = variance.unflatten(-1, (-1, BAND)).mean(-1)
    evidence = (quality * coverage / valid.shape[1])[:, :, None].expand_as(variance)
    return torch.stack((variance.log1p(), variance / (signal_power + variance + 1.e-4), evidence), dim=1), period


def gain_head():
    head = nn.Sequential(
        nn.Conv2d(11, 24, (3, 5), padding=(1, 2)), nn.SiLU(),
        nn.Conv2d(24, 24, (5, 3), padding=(4, 1), dilation=(2, 1)), nn.SiLU(),
        nn.Conv2d(24, 1, 1),
    )
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    return head


class UnifiedRepetitionGainRestorer(nn.Module):
    """Keep the native or synchronized anchor phase and learn a local real gain."""

    def __init__(self):
        super().__init__()
        self.parent = UnifiedJointClockRestorer()
        self.head = gain_head()

    def prepare(self, received):
        anchor = self.parent(received)
        spectral = self.parent.spectral
        spectrum, scale = spectral.analyse(anchor)
        observations = window_features(spectrum, spectral.frequency, spectral.hop_phase)
        base = F.avg_pool2d(observations, (1, BAND))
        power = spectrum.abs().square().unflatten(-1, (-1, BAND)).mean(-1)
        repeat, period = repeat_difference_features(anchor / scale, spectral.window, power)
        return GainBasis(anchor, spectrum, scale, power, torch.cat((base, repeat), dim=1), period)

    def gains(self, features, head, use_repetition):
        if not use_repetition:
            features = torch.cat((features[:, :8], torch.zeros_like(features[:, 8:])), dim=1)
        return MAX_GAIN_EDIT * head(features).squeeze(1).tanh()

    def correct(self, basis, head, use_repetition):
        change = self.gains(basis.features, head, use_repetition)
        edit = basis.spectrum * change.repeat_interleave(BAND, dim=-1)
        waveform = basis.anchor + basis.scale * overlap_spectrum(edit, self.parent.spectral.window)
        return waveform, change

    def forward(self, received):
        return self.correct(self.prepare(received), self.head, use_repetition=True)[0]
