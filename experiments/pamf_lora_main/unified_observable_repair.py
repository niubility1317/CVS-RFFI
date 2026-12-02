"""Generate native IQ edits in a basis constructed only from available waveforms."""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_multiscale_repair import bounded


ACTIONS = ('gain', 'phase', 'observed_difference', 'alternate_difference', 'curvature', 'delay')
SEGMENTS = 8
RMS_LIMIT = .18


def align_unit(wave, reference):
    wave = wave / rms(wave)
    dot = (reference * wave.conj()).mean(-1, keepdim=True)
    rotation = torch.where(dot.abs() > 1.e-6, dot / dot.abs().clamp_min(1.e-6), 1.)
    return wave * rotation


def observation_context(received, reference, alternate):
    scale = rms(reference)
    unit = reference / scale
    raw, other = align_unit(received, unit), align_unit(alternate, unit)
    before = torch.cat((unit[:, :1], unit[:, :-1]), dim=1)
    after = torch.cat((unit[:, 1:], unit[:, -1:]), dim=1)
    basis = torch.stack((unit, 1j * unit, raw - unit, other - unit,
                         .5 * (before + after) - unit, .5 * (after - before)), dim=1)
    basis = basis / rms(basis).clamp_min(.10)
    amplitude = torch.stack((received.abs() / scale, unit.abs(), alternate.abs() / scale), dim=1)
    relation = basis * unit[:, None].conj()
    features = torch.cat((amplitude.log1p(), basis.abs().log1p(),
                          relation.real.clamp(-4., 4.), relation.imag.clamp(-4., 4.)), dim=1)
    return basis, F.adaptive_avg_pool1d(features, SEGMENTS)


def synthesize(basis, coefficients):
    local = F.interpolate(coefficients, size=basis.shape[-1], mode='linear', align_corners=False)
    return (basis * local).sum(1)


class ObservableRepair(nn.Module):
    """A shared IQ-only policy for continuous localized waveform corrections."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv1d(3 + 3 * len(ACTIONS), 32, 3, padding=1), nn.SiLU(),
                                      nn.Conv1d(32, 32, 3, padding=1), nn.SiLU())
        self.action = nn.Conv1d(32, len(ACTIONS), 1)
        self.enable = nn.Linear(64, 1)
        for head in (self.action, self.enable):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.register_buffer('threshold', torch.tensor(1.))

    def predict(self, features):
        hidden = self.features(features)
        summary = torch.cat((hidden.mean(-1), hidden.amax(-1)), dim=1)
        return self.action(hidden).tanh(), self.enable(summary)

    @staticmethod
    def edit(reference, basis, coefficients):
        return rms(reference) * bounded(synthesize(basis, coefficients), RMS_LIMIT)

    def readouts(self, received, reference, alternate):
        basis, features = observation_context(received, reference, alternate)
        coefficients, active = self.predict(features)
        edit = self.edit(reference, basis, coefficients)
        probability = active.sigmoid()
        return reference + probability * edit, reference + (probability > self.threshold) * edit

    def forward(self, received, reference, alternate):
        return self.readouts(received, reference, alternate)[0]
