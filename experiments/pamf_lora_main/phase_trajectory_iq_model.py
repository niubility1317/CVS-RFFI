"""Estimate a physical phase trajectory without gating away its supervised gradient."""

import torch
from torch import nn
from torch.nn import functional as F

from .channel_phase_transport_iq_model import ARMS as TRANSPORT_ARMS, HOP, TransportRestorer
from .factorized_iq_restore import ConvStack, iq, power
from .overlap_innovation_iq_model import OverlapRestorer


ARMS = ("trajectory_direct", "trajectory_curriculum")


def rotation_from_rate(rate, length):
    velocity = F.interpolate(rate[:, None], size=length, mode="linear", align_corners=False)[:, 0]
    phase = velocity.cumsum(-1)
    phase = phase - phase[:, length // 2:length // 2 + 1]
    return torch.polar(torch.ones_like(phase), -phase)


class RepeatedPhaseFrame(nn.Module):
    """Use local lag products and phase evidence shared by similar distant windows."""

    def __init__(self):
        super().__init__()
        self.encoder = ConvStack(47, 1, (1, 3, 12, 24))

    @staticmethod
    def statistic(product, normalizer):
        z = product.mean(-1) / normalizer.clamp_min(1e-5)
        return torch.cat((iq(z), z.abs()[:, None]), 1)

    def forward(self, y):
        chunks = y.unflatten(-1, (-1, HOP))
        energy = power(chunks).squeeze(-1)
        local = []
        for lag in (1, 4, 16):
            a, b = chunks[..., lag:], chunks[..., :-lag]
            local.append(self.statistic(a * b.conj(), (power(a) * power(b)).clamp_min(1e-12).sqrt()[..., 0]))
        distant = []
        count = chunks.shape[1]
        for offset in (1, 2, 4, 8, 16, 32):
            if offset >= count:
                distant.append(y.real.new_zeros((len(y), 3, count)))
            else:
                a, b = chunks[:, offset:], chunks[:, :-offset]
                norm = (energy[:, offset:] * energy[:, :-offset]).clamp_min(1e-12).sqrt()
                matching = self.statistic(a * b.conj(), norm)
                distant.append(F.pad(matching, (offset, 0)))
        context = torch.cat(distant, 1)
        whole = context.mean(-1, keepdim=True).expand_as(context)
        time = torch.linspace(-1, 1, count, device=y.device, dtype=y.real.dtype)
        features = torch.cat((*local, context, whole, energy.add(.005).log()[:, None],
                              time[None, None].expand(len(y), 1, -1)), 1)
        rate = .035 * self.encoder(features)[:, 0].tanh()
        return rate, context[:, 2::3].amax(1)


class TrajectoryRestorer(TransportRestorer):
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("Unknown direct phase trajectory configuration")
        super().__init__(TRANSPORT_ARMS[0])
        self.arm = arm
        self.framer = RepeatedPhaseFrame()

    def first_evidence(self, frames, observed, _features, supervision=None):
        rate, coherence = self.framer(observed)
        used = rate
        if supervision is not None and self.arm == ARMS[1]:
            reference, fraction = supervision
            used = (1. - fraction) * rate + fraction * reference
        rotation = rotation_from_rate(used, observed.shape[-1])
        guide, correction, precision = self.in_phase_frame(frames, observed, rotation)
        return guide, correction, precision, None, (rotation, rate, coherence)

    def second_evidence(self, frames, observed, guide, framing):
        return OverlapRestorer.second_evidence(self, frames, observed, guide, framing)


def trajectory_loss(framing, phase_rate, active):
    _, predicted, _ = framing
    truth = phase_rate * active[:, None]
    error = (predicted - truth) * HOP
    norm = .025 + (truth * HOP).abs().mean(-1, keepdim=True)
    local = F.smooth_l1_loss(error / norm, torch.zeros_like(error), beta=.45)
    integrated = error.cumsum(-1)
    integrated = integrated - integrated[:, integrated.shape[1] // 2:integrated.shape[1] // 2 + 1]
    phase_agreement = torch.polar(torch.ones_like(integrated), integrated).mean(-1).abs()
    return .46 * local + .22 * (1 - phase_agreement).mean()
