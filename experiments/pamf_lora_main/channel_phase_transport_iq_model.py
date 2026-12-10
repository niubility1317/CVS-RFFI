"""Learn packet-local phase transport while keeping the receiver-domain operator exact."""

import torch
from torch import nn
from torch.nn import functional as F

from .factorized_iq_restore import iq
from .overlap_innovation_iq_model import GAIN_ARMS, OverlapRestorer


ARMS = ("transport_first_gain", "transport_both_gains")
PHASE_SOURCE = "practical_exact_main_operator_v1"
HOP = 32


def lag_summary(wave):
    lag = F.pad(wave[:, 1:] * wave[:, :-1].conj(), (1, 0)).unflatten(-1, (-1, HOP))
    mean = lag.mean(-1)
    amplitude = lag.abs().mean(-1)
    return mean, amplitude


class AdaptivePhaseFrame(nn.Module):
    """Weight several phase-rate estimates with local coherence and learned corrections."""

    def __init__(self):
        super().__init__()
        self.evidence = nn.Sequential(
            nn.Conv1d(12, 48, 5, padding=2), nn.SiLU(),
            nn.Conv1d(48, 48, 5, padding=4, dilation=2), nn.SiLU(),
            nn.Conv1d(48, 5, 1),
        )

    def forward(self, observed):
        lag, envelope = lag_summary(observed)
        f = torch.cat((iq(lag), envelope[:, None]), 1)
        averages = torch.stack([F.avg_pool1d(f, q, stride=1, padding=q // 2, count_include_pad=False)
                                for q in (1, 5, 17)], 1)
        c = torch.complex(averages[:, :, 0], averages[:, :, 1])
        norm = averages[:, :, 2].clamp_min(1e-6)
        coherence = (c.abs() / norm).clamp(0., 1.)
        v = c / norm
        stats = torch.cat((v.real, v.imag, coherence, norm.log().clamp(-6., 3.)), 1)
        logits, correction, gate = self.evidence(stats).split((3, 1, 1), 1)
        reliability = ((logits + 2 * coherence).softmax(1) * v).sum(1)
        rate = reliability.angle() + .18 * correction[:, 0].tanh()
        retained = gate[:, 0].sigmoid() * reliability.abs().clamp(0., 1.)
        rate = rate * retained
        per_sample = F.interpolate(rate[:, None], size=observed.shape[-1], mode="linear",
                                   align_corners=False)[:, 0]
        cumulative = per_sample.cumsum(-1)
        phase = cumulative - cumulative[:, observed.shape[-1] // 2:observed.shape[-1] // 2 + 1]
        return torch.polar(torch.ones_like(phase), -phase), rate, retained


class TransportRestorer(OverlapRestorer):
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("Unknown phase-transport configuration")
        super().__init__(GAIN_ARMS[1])
        self.arm = arm
        self.framer = AdaptivePhaseFrame()

    def in_phase_frame(self, frames, observed, rotation):
        stationary = observed * rotation
        lag1 = F.pad(stationary[:, 1:] * stationary[:, :-1].conj(), (1, 0))
        lag8 = F.pad(stationary[:, 8:] * stationary[:, :-8].conj(), (8, 0))
        features = torch.cat((iq(stationary), iq(lag1), iq(lag8), iq(stationary.square())), 1)
        guide = stationary + .9 * self.coarse_guide(features)
        correction, precision, _ = self.first_gain(frames, stationary, guide, quadratic=False,
                                                   innovation_phase=True)
        return guide * rotation.conj(), correction * rotation.conj(), precision

    def first_evidence(self, frames, observed, _features, supervision=None):
        rotation, rate, retained = self.framer(observed)
        guide, correction, precision = self.in_phase_frame(frames, observed, rotation)
        return guide, correction, precision, None, (rotation, rate, retained)

    def second_evidence(self, frames, observed, guide, framing):
        if self.arm == ARMS[0]:
            return super().second_evidence(frames, observed, guide, framing)
        rotation = framing[0]
        proposal, precision = self.second_gain(frames, observed * rotation, guide * rotation)
        return proposal * rotation.conj(), precision, rotation


def phase_loss(framing, phase_rate, active):
    _, predicted, _ = framing
    target = phase_rate * active[:, None]
    error = (predicted - target + torch.pi).remainder(2 * torch.pi) - torch.pi
    # The known receiver phase is supervised at a short and a longer lag.
    local = F.smooth_l1_loss(error, torch.zeros_like(error), beta=.006)
    pair = F.avg_pool1d(error[:, None], 4, stride=1, padding=0)[:, 0]
    drift = (1 - (HOP * pair).cos()).mean()
    return 4. * local + .10 * drift
