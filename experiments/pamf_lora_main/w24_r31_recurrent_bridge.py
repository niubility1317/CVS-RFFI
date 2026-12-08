"""Update native IQ along a shared, constrained three-stage recovery path."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_restoration.models import Block
from .w24_observation_residual import CHIRP_POINTS, chirp_shape, offband_power
from .w24_r31_aperture_complement import packet_norm, scale_packet
from .w24_r31_dual_band import DualBandTransfer
from .w24_r31_native_transfer import realize_edit, smooth


TRAJECTORY_ARMS = {'native_trajectory_rollout': False, 'native_trajectory_replay': True}
TRAJECTORY_FRACTIONS = (.4, .7, 1.)
REPLAY_WEIGHT = .35
REPLAY_PERTURBATION = .35
TRAJECTORY_METRICS = ('stage1_w24_mse', 'stage2_w24_mse', 'stage3_w24_mse',
                      'replay_start_w24_mse', 'replay_final_w24_mse')


class TrajectoryContext(nn.Module):
    def __init__(self):
        super().__init__()
        self.fine = nn.Conv1d(11, 24, 7, padding=3)
        self.reduce = nn.Conv1d(24, 32, 8, stride=4, padding=2)
        self.coarse = nn.Sequential(Block(32, 32, dilation=2), Block(32, 32, dilation=6))
        self.merge = nn.Conv1d(56, 24, 5, padding=2)
        self.output = nn.Conv1d(24, 2, 1)
        nn.init.normal_(self.output.weight, std=.003)
        nn.init.zeros_(self.output.bias)

    def forward(self, fields):
        fine = F.silu(self.fine(fields.flatten(0, 1)))
        coarse = self.coarse(self.reduce(fine))
        coarse = F.interpolate(coarse, size=fine.shape[-1], mode='linear', align_corners=False)
        residual = self.output(F.silu(self.merge(torch.cat((fine, coarse), dim=1)))).tanh()
        return torch.complex(*residual.unbind(1)).unflatten(0, fields.shape[:2])


class RecurrentBandTransfer(DualBandTransfer):
    """Condition each step on the actual correction retained by the budget."""

    def __init__(self):
        super().__init__()
        self.context = TrajectoryContext()

    def stages(self, observed, anchor, base, old, radius, active, *, start=None):
        proposal = self.proposal(observed, anchor, base)
        baseline = base.unflatten(-1, (-1, CHIRP_POINTS)) * self.chirp.conj()
        averaged = smooth(baseline, 9)
        phase = torch.where(averaged.abs() > 1e-7, averaged / averaged.abs().clamp_min(1e-7), 1.)
        frame = self.chirp * phase
        sigma = (offband_power(observed) / math.log(2.)).clamp_min(1e-5).sqrt()[:, None, None]
        level = sigma.log().expand_as(baseline.real)
        distance = self.boundary_distance.expand_as(level)
        fractions = TRAJECTORY_FRACTIONS if start is None else TRAJECTORY_FRACTIONS[1:]
        previous = 0. if start is None else TRAJECTORY_FRACTIONS[0]
        current = torch.zeros_like(base) if start is None else start
        edits = []
        for fraction in fractions:
            restored = base + current
            waves = torch.stack((observed - restored, current, anchor - restored, base), dim=1)
            waves = (waves.unflatten(-1, (-1, CHIRP_POINTS)).transpose(1, 2)
                     * (frame.conj() / sigma).unsqueeze(2))
            progress = torch.full_like(level, fraction)
            fields = torch.cat((waves.real.asinh(), waves.imag.asinh(),
                                torch.stack((level, distance, progress), dim=2)), dim=2)
            step = fraction - previous
            innovation = (self.context(fields) * frame * sigma).flatten(-2)
            current = realize_edit(current + step * (proposal + innovation), base, old, radius, active)
            edits.append(current)
            previous = fraction
        return tuple(edits)

    def forward(self, *inputs):
        return self.stages(*inputs)[-1]


def replay_start(inputs, target, teacher, scale):
    """Perturb a feasible first step with known noise from the other source view."""
    observed, _, base, old, radius, active = inputs
    noise = (observed - (base + target)).unflatten(0, (-1, 2))
    units = scale.unflatten(0, (-1, 2))
    other = (noise.flip(1) * (units.flip(1) / units)).flatten(0, 1)
    direction = chirp_shape(other, base)
    size = REPLAY_PERTURBATION * packet_norm(teacher) / packet_norm(direction).clamp_min(1e-10)
    synthetic = TRAJECTORY_FRACTIONS[0] * teacher + scale_packet(direction, size)
    return realize_edit(synthetic, base, old, radius, active)
