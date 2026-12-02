"""Native dual-branch residual filtering with bounded neighbour differences."""

import torch
from torch import nn

from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_restoration.models import zero_output


LAGS = (1, 2, 4, 8)
RMS_LIMIT = .12


def neighbours(value):
    """Keep boundaries on the original sample grid."""
    forward = tuple(torch.cat((value[:, lag:], value[:, -1:].expand(-1, lag)), dim=1) for lag in LAGS)
    backward = tuple(torch.cat((value[:, :1].expand(-1, lag), value[:, :-lag]), dim=1) for lag in LAGS)
    return forward + backward


def correlation(left, right):
    power = (1. + left.abs().square()) * (1. + right.abs().square())
    return left * right.conj() / power.sqrt()


class LagResidualFusion(nn.Module):
    """Shared complex residual prediction on any registered native grid."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(15, 24, 5, padding=2), nn.SiLU(),
            nn.Conv1d(24, 24, 5, padding=6, dilation=3), nn.SiLU(),
            nn.Conv1d(24, 24, 5, padding=12, dilation=6), nn.SiLU(),
        )
        self.output = zero_output(nn.Conv1d(48, 2 * (2 + 2 * len(LAGS)), 1))

    def contributions(self, received, reference, alternate):
        scale = rms(reference)
        raw, anchor, other = (value / scale for value in (received, reference, alternate))
        observed, disagreement = raw - anchor, other - anchor
        shifted = neighbours(anchor)
        directions = tuple(value - anchor for value in shifted)
        relations = tuple(correlation(anchor, value) for value in (observed, other, shifted[0]))
        powers = tuple(value.abs().log1p() for value in (anchor, raw, other, observed, disagreement))
        slopes = tuple(value.abs().log1p() for value in directions[:len(LAGS)])
        inputs = torch.stack((*powers, *(v for c in relations for v in (c.real, c.imag)), *slopes), dim=1)
        hidden = self.features(inputs)
        shared = hidden.mean(-1, keepdim=True).expand_as(hidden)
        real, imag = (.25 * self.output(torch.cat((hidden, shared), dim=1)).tanh()).chunk(2, dim=1)
        edits = torch.complex(real, imag) * torch.stack((anchor, observed, *directions), dim=1)
        return scale, edits[:, :2].sum(1), edits[:, 2:].sum(1)

    @staticmethod
    def apply(reference, scale, correction):
        limited = correction * (RMS_LIMIT / rms(correction)).clamp_max(1.)
        return reference + scale * limited

    def readouts(self, received, reference, alternate):
        scale, point, lag = self.contributions(received, reference, alternate)
        return self.apply(reference, scale, point), self.apply(reference, scale, point + lag)

    def forward(self, received, reference, alternate):
        scale, point, lag = self.contributions(received, reference, alternate)
        return self.apply(reference, scale, point + lag)
