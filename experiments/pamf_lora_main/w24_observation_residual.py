"""Estimate additive complex interference in DURA's observation coordinates."""

import torch
from torch import nn

from experiments.pamf_restoration.models import complex_iq, pair

from .w24_native_dura import capture_scale


class ObservationResidual(nn.Module):
    """Separate a pointwise noise estimate from the action and clean-IQ priors."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(4, 24, 9, padding=4),
            nn.SiLU(),
            nn.Conv1d(24, 24, 9, dilation=4, padding=16),
            nn.SiLU(),
            nn.Conv1d(24, 24, 9, dilation=16, padding=64),
            nn.SiLU(),
            nn.Conv1d(24, 2, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, observed, predicted_received):
        discrepancy = observed - predicted_received
        return complex_iq(self.network(torch.cat((pair(observed), pair(discrepancy)), dim=1)))


def observation_context(dura, raw):
    scale = capture_scale(raw)
    observed = raw / scale
    received = pair(observed)
    coarse, action, variance = dura.estimate(received)
    predicted_received = action(complex_iq(coarse))
    return scale, observed, received, coarse, action, variance, predicted_received


def restore_with_residual(dura, residual, raw):
    scale, observed, received, coarse, action, variance, predicted = observation_context(dura, raw)
    measured = observed - residual(observed, predicted)
    output = dura.unroll(received, coarse, action, variance, measurement=measured)
    return complex_iq(output) * scale
