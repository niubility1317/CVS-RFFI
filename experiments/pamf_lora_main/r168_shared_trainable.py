"""A native-length, IQ-only shared estimator and R168 normal-equation solver."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .shared_iq_restorer import solve_receive_increment
from .simulator_joint_restorer import INITIAL_STEPS, RIDGE_FLOOR


PATHS = 6
WINDOW = 256
HOP = 128


def energy(wave):
    return wave.abs().square().mean(-1, keepdim=True)


def complex_channels(values):
    real, imag = values.chunk(2, dim=1)
    return torch.complex(real, imag)


class ReceiveAction(NamedTuple):
    indices: torch.Tensor
    weights: torch.Tensor
    direct: torch.Tensor
    image: torch.Tensor
    identity: torch.Tensor

    @classmethod
    def compile(cls, shifts, direct, image, identity, edge):
        n = direct.size(-1)
        time = torch.arange(n, device=shifts.device, dtype=shifts.dtype)
        grid = time - shifts
        base = grid.floor()
        indices = base.to(torch.long)[..., None] + torch.arange(-3, 5, device=grid.device)
        distance = grid[..., None] - indices
        weights = torch.sinc(distance) * torch.sinc(distance / 4)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-5)
        # The edge weight mixes zero context and reflection, only off the native aperture.
        valid = (indices >= 0) & (indices < n)
        weights = weights * torch.where(valid, 1., edge[:, None, :, None])
        reflected = (indices + n - 1).remainder(2 * (n - 1)) - (n - 1)
        indices = reflected.abs().reshape(len(shifts), -1)
        return cls(indices, weights, direct, image, identity)

    def apply(self, wave):
        paths = (wave.gather(1, self.indices).reshape_as(self.weights) * self.weights).sum(-1)
        propagated = self.direct * paths + self.image * paths.conj()
        return self.identity * wave + propagated.sum(1)

    def adjoint(self, wave):
        values = self.direct.conj() * wave[:, None, :] + self.image * wave[:, None, :].conj()
        weighted = (values[..., None] * self.weights).flatten(1)
        real = wave.real.new_zeros(wave.shape).scatter_add(1, self.indices, weighted.real)
        imag = wave.real.new_zeros(wave.shape).scatter_add(1, self.indices, weighted.imag)
        return self.identity.conj() * wave + torch.complex(real, imag)


class Estimate(NamedTuple):
    action: ReceiveAction
    observation: torch.Tensor
    variance: torch.Tensor


def solve(observed, action, variance):
    """Match the R168 12-step initialization, with a nonnegative residual noise power."""
    scale = energy(observed).clamp_min(1e-12).sqrt()
    y = observed / scale
    nominal = variance / scale.square()
    ridge = RIDGE_FLOOR + nominal
    weight = ridge.reciprocal()
    anchor = RIDGE_FLOOR * weight * y
    rhs = weight * action.adjoint(y - action.apply(anchor))
    delta = solve_receive_increment(rhs, action, weight, INITIAL_STEPS)
    return (anchor + delta) * scale


class SharedRestorer(nn.Module):
    """One estimator for native 256- and 8192-point IQ with shared learned parameters."""

    def __init__(self):
        super().__init__()
        self.lags = (1, 4, 16, 20, 64, 128, 256, 512, 1024)
        width = 24
        self.samples = nn.Sequential(nn.Conv1d(3, width, 9, padding=4), nn.SiLU(),
                                     nn.Conv1d(width, width, 9, padding=4), nn.SiLU())
        self.context = nn.Sequential(nn.Linear(width + 2 * len(self.lags) + 2, 64), nn.SiLU(),
                                     nn.Linear(64, 3 + PATHS + 4 + 4 * PATHS))
        self.variance_head = nn.Linear(width, 1)
        self.local = nn.Conv1d(width, 4 * PATHS, 3, padding=1)
        self.disturbance = nn.Sequential(nn.Conv1d(width, width, 9, padding=4), nn.SiLU(),
                                         nn.Conv1d(width, 2, 1))
        self.register_buffer("initial_delays", torch.tensor([-4., 0., 2., 6., 12., 24.]))
        for head in (self.context[-1], self.local, self.disturbance[-1]):
            nn.init.normal_(head.weight, std=.002)
            nn.init.zeros_(head.bias)
        with torch.no_grad():
            self.context[-1].bias[3 + PATHS + 1] = 1.
            self.variance_head.weight.zero_()
            self.variance_head.bias.fill_(-4.)

    def encode(self, received):
        scale = energy(received).clamp_min(1e-12).sqrt()
        wave = received / scale
        features = self.samples(torch.stack((wave.real, wave.imag, wave.abs()), dim=1))
        correlations = []
        for lag in self.lags:
            if lag < wave.size(-1):
                product = wave[:, lag:] * wave[:, :-lag].conj()
                correlations.append(product.mean(-1))
            else:
                correlations.append(wave[:, 0] * 0.)
        stats = torch.stack(correlations, -1)
        context = torch.cat((features.mean(-1), stats.real, stats.imag, scale.log().clamp(-8, 8),
                             (wave.abs().square().std(dim=-1, keepdim=True))), -1)
        return features, scale, self.context(context)

    def raw_action(self, features):
        return self.local(F.avg_pool1d(features, WINDOW, stride=HOP))

    def compile_action(self, received, values, local):
        clock, delays, scalars, taps = values.split((3, PATHS, 4, 4 * PATHS), -1)
        taps = taps.tanh()[:, :, None] + .22 * local.tanh()
        taps = F.interpolate(taps, size=received.size(-1), mode="linear", align_corners=False)
        direct, image = complex_channels(taps[:, :2 * PATHS]), .35 * complex_channels(taps[:, 2 * PATHS:])
        delay = self.initial_delays + 10. * delays.tanh()
        delay = delay.sort(dim=1).values
        coordinate = torch.linspace(-1., 1., received.size(-1), device=received.device)
        shifts = delay[:, :, None] + 32. * clock[:, :1, None].tanh()
        shifts = shifts + 2. * clock[:, 1:2, None].tanh() * coordinate
        phase = (2. * torch.pi * clock[:, 2:3].tanh() * coordinate
                 + torch.pi * scalars[:, :1].tanh() * coordinate.square())
        direct = direct * torch.polar(torch.ones_like(phase), phase)[:, None, :]
        identity = torch.complex(scalars[:, 1:2].tanh(), .5 * scalars[:, 2:3].tanh())
        edge = scalars[:, 3:4].sigmoid()
        return ReceiveAction.compile(shifts, direct, image, identity, edge)

    def estimate(self, received):
        features, scale, values = self.encode(received)
        action = self.compile_action(received, values, self.raw_action(features))
        nominal = .5 * self.variance_head(features.mean(-1)).sigmoid()
        correction = complex_channels(self.disturbance(features))[:, 0]
        budget = 1.5 * nominal.sqrt()
        fraction = (budget / energy(correction).clamp_min(1e-8).sqrt()).clamp(max=1.)
        return Estimate(action, received - scale * fraction * correction, scale.square() * nominal)

    def forward(self, received):
        estimate = self.estimate(received)
        return solve(estimate.observation, estimate.action, estimate.variance)
