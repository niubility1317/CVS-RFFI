"""Keep the half-strength magnitude and switch its phase only with observed support."""

import torch
from torch import nn

from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_lora_main.unified_stage_tail_cascade import stage_transfer
from experiments.pamf_restoration.models import complex_iq, pair


GROUPS = 16
MAX_RISK_SCORE = 2.


def grouped_moments(values):
    windows = values.unflatten(-1, (GROUPS, -1))
    power = windows.abs().square().mean(-1)
    left, right = (0, 1, 2), (1, 2, 0)
    cross = (windows[:, left].conj() * windows[:, right]).mean(-1)
    coherence = cross / ((power[:, left] + .01) * (power[:, right] + .01)).sqrt()
    return torch.cat((power.log1p(), coherence.real, coherence.imag), dim=1)


def phase_features(received, reference, staged):
    values = torch.stack((received, reference, staged), dim=1) / rms(reference).unsqueeze(1)
    frequency = torch.fft.fft(values, norm='ortho')
    return torch.cat((grouped_moments(values), grouped_moments(frequency)), dim=1)


class PhaseRiskHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(18, 32, 3, padding=1), nn.SiLU(),
            nn.Conv1d(32, 32, 3, padding=1), nn.SiLU(),
        )
        self.regress = nn.Sequential(nn.Linear(64, 24), nn.SiLU(), nn.Linear(24, 1))

    def forward(self, features):
        hidden = self.encoder(features)
        pooled = torch.cat((hidden.mean(-1), hidden.amax(-1)), dim=1)
        return MAX_RISK_SCORE * self.regress(pooled).squeeze(1).tanh()


class PracticalPhaseRiskRecovery(nn.Module):
    """The two native restorations provide magnitude and phase on the same sample grid."""

    def __init__(self, strong, staged):
        super().__init__()
        self.strong = strong.eval().requires_grad_(False)
        self.staged = staged.eval().requires_grad_(False)
        self.risk = PhaseRiskHead()
        self.register_buffer('threshold', torch.tensor(MAX_RISK_SCORE))

    def readouts(self, received, reference, _alternate):
        staged, valid = self.staged.selected(received)
        switched = stage_transfer(reference, staged, 1., 0.)
        scores = self.risk(phase_features(received, reference, staged))
        combined = torch.where((scores > self.threshold)[:, None], switched, staged)
        if not bool(valid & scores.isfinite().all() & switched.isfinite().all() & combined.isfinite().all()):
            raise FloatingPointError('Invalid native phase-risk recovery')
        return switched, combined

    def forward(self, received):
        validate_native_iq(received)
        paired = received.ndim == 3
        inputs, valid = self.strong.prepare(complex_iq(received) if paired else received)
        result = self.readouts(*inputs)[1]
        if not bool(valid):
            raise FloatingPointError('Invalid frozen strong recovery')
        return pair(result) if paired else result
