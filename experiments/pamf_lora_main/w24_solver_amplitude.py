"""Calibrate how much of DURA's phase-preserving amplitude update to retain."""

import torch
from torch import nn
from torch.nn import functional as F

from .w24_observation_residual import CHIRP_POINTS, anchor_projection


BLOCK = 64


def windows(value):
    return value.unflatten(-1, (-1, CHIRP_POINTS // BLOCK, BLOCK))


def amplitude_features(observed, measured, solved, predicted, log_variance):
    def rms(value):
        return windows(value).abs().square().mean(-1).sqrt()

    axis = measured / measured.abs().clamp_min(1e-12)
    update = solved - measured
    radial = (update * axis.conj()).real
    weight = rms(update).clamp_min(1e-6)
    features = (
        rms(measured).log1p(),
        rms(observed - measured).log1p(),
        weight.log1p(),
        (windows(radial).mean(-1) / weight).clamp(-1, 1),
        rms(predicted - measured).log1p(),
        rms(predicted - solved).log1p(),
        rms(observed - solved).log1p(),
        (log_variance[:, None, None] / 8).expand_as(weight),
    )
    return torch.stack(features, dim=-2)


class SolverAmplitudeGate(nn.Module):
    """One bounded amplitude weight per 64 native samples of each chirp."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(8, 24, 3, padding=1), nn.SiLU(),
            nn.Conv1d(24, 24, 3, dilation=2, padding=2), nn.SiLU(),
            nn.Conv1d(24, 1, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.ones_(self.network[-1].bias)

    def forward(self, features):
        return self.network(features.flatten(0, 1)).squeeze(1).unflatten(0, features.shape[:2])


def amplitude_mix(measured, solved, weight):
    weight = weight.clamp(0, 1)[..., None]
    a, b = windows(measured), windows(solved)
    blend = a + weight * (b - a)
    # Preserve exact historical endpoints, including for clean bypass.
    return torch.where(weight == 0, a, torch.where(weight == 1, b, blend)).flatten(-3)


@torch.no_grad()
def optimal_amplitude_weight(measured, solved, exact):
    """Native-IQ least-squares optimum on each bounded segment."""
    edit = windows(solved - measured)
    wanted = windows(exact - measured)
    energy = edit.abs().square().mean(-1)
    cross = (edit.conj() * wanted).real.mean(-1)
    return (cross / energy.clamp_min(1e-12)).clamp(0, 1), energy


def amplitude_gate_loss(weight, measured, solved, exact):
    optimal, power = optimal_amplitude_weight(measured, solved, exact)
    emphasis = (power / power.mean((-2, -1), keepdim=True).clamp_min(1e-10)).clamp_max(4)
    return (emphasis * F.smooth_l1_loss(weight, optimal, beta=.15, reduction='none')).mean()


def project_received_update(action, latent, measured, removed):
    """Compare observations after mapping the latent solution back through the action."""
    return anchor_projection(measured, removed, action(latent))


def mix_received_update(measured, proposal, removed, weight):
    mixed = amplitude_mix(measured, proposal, weight)
    # Window-wise acceptance can reintroduce a chirp-wide complex gain.
    return anchor_projection(measured, removed, mixed)
