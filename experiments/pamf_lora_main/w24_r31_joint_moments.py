"""Two DURA consistency steps with conditional signal and noise moments."""

from typing import NamedTuple

import torch
from torch import nn

from .w24_observation_residual import nominal_chirp
from .w24_r31_fixed_dose import redirect_edit
from .w24_r31_native_transfer import realize_edit
from .w24_r31_wavelet import carrier_frame, haar_analysis, haar_synthesis


INDEPENDENT_ARM = 'native_joint_moments_independent'
CROSSED_ARM = 'native_joint_moments_crossed'
MOMENT_ARMS = {
    INDEPENDENT_ARM: '20261209-phase1-lora-dura-r31-joint-moments-independent-s2026120773-r01',
    CROSSED_ARM: '20261209-phase1-lora-dura-r31-joint-moments-crossed-s2026120773-r01',
}
MOMENT_MODES = ('nominal', 'first_matched', 'final_matched', 'final_native')
MOMENT_OBJECTIVE = 'r174_native_paired_joint_moments_v1'
MOMENT_STAGES = 2
BLOCK = 4
DIMENSION = 2 * BLOCK
RANK = 2
MOMENT_SIZE = DIMENSION * (1 + RANK)


def analyze(wave):
    """Pack the six orthogonal Haar bands as local real I/Q vectors."""
    coarse, details = haar_analysis(wave)
    bands = (*details, coarse)
    blocks = tuple(torch.view_as_real(band.contiguous()).reshape(*band.shape[:-1], -1, DIMENSION)
                   for band in bands)
    return torch.cat(blocks, dim=-2), tuple(block.shape[-2] for block in blocks)


def synthesize(blocks, layout):
    parts = blocks.reshape(*blocks.shape[:-1], BLOCK, 2).contiguous().split(layout, dim=-3)
    bands = tuple(torch.view_as_complex(part).flatten(-2) for part in parts)
    return haar_synthesis(bands[-1], bands[:-1])


def multiply(matrix, vector):
    return (matrix @ vector.unsqueeze(-1)).squeeze(-1)


def solve(innovation, mean, noise_covariance, residual_covariance, transfer):
    """Condition x = mean + transfer @ n + u on the exact observation x + n."""
    identity = torch.eye(innovation.shape[-1], dtype=innovation.dtype, device=innovation.device)
    affine = identity + transfer
    noise_cross = noise_covariance @ affine.mT
    total = affine @ noise_cross + residual_covariance
    whitened, _ = torch.linalg.solve_ex(total, (innovation - mean).unsqueeze(-1))
    noise = (noise_cross @ whitened).squeeze(-1)
    return innovation - noise, noise


def covariance(values, floor):
    diagonal, factors = values.split((DIMENSION, DIMENSION * RANK), dim=-1)
    columns = .3 * factors.tanh().reshape(*factors.shape[:-1], DIMENSION, RANK)
    return (floor + (.5 + 2. * diagonal.tanh()).exp()).diag_embed() + columns @ columns.mT


class Coordinates(NamedTuple):
    carrier: torch.Tensor
    sigma: torch.Tensor
    layout: tuple

    def analysis(self, wave):
        aligned = wave.reshape_as(self.carrier) * self.carrier.conj() / self.sigma
        return analyze(aligned)[0]

    def synthesis(self, blocks):
        return (synthesize(blocks, self.layout) * self.carrier * self.sigma).flatten(-2)


class Step(NamedTuple):
    signal: torch.Tensor
    noise: torch.Tensor
    mean: torch.Tensor
    noise_covariance: torch.Tensor
    residual_covariance: torch.Tensor
    transfer: torch.Tensor


class JointMoments(nn.Module):
    """Infer local block moments and solve signal and realized noise jointly."""

    def __init__(self, *, crossed):
        super().__init__()
        self.crossed = crossed
        self.register_buffer('chirp', nominal_chirp(), persistent=False)
        self.mean = nn.Sequential(nn.Linear(2 * DIMENSION + 3, 48), nn.SiLU(), nn.Linear(48, DIMENSION))
        self.moments = nn.Sequential(
            nn.Linear(5 * DIMENSION + 4, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(),
        )
        self.covariances = nn.Linear(64, 2 * MOMENT_SIZE)
        nn.init.normal_(self.mean[-1].weight, std=.003)
        nn.init.zeros_(self.mean[-1].bias)
        nn.init.normal_(self.covariances.weight, std=.003)
        nn.init.zeros_(self.covariances.bias)
        if crossed:
            self.transfer = nn.Linear(64, DIMENSION * (DIMENSION + 1))
            nn.init.zeros_(self.transfer.weight)
            nn.init.zeros_(self.transfer.bias)

    def posterior(self, innovation, anchor, baseline, band, position, sigma):
        # Mean uses corresponding blocks from the other chirps. The central
        # observation is reserved for the consistency solve and moment cues.
        peer = (innovation.sum(1, keepdim=True) - innovation) / (innovation.shape[1] - 1)
        baseline_peer = (baseline.sum(1, keepdim=True) - baseline) / (baseline.shape[1] - 1)
        mean_features = torch.cat((peer.asinh(), baseline_peer.asinh(), band, position, sigma), dim=-1)
        mean = 1.5 * self.mean(mean_features).tanh()
        current = torch.zeros_like(innovation)
        stages = []
        for index in range(MOMENT_STAGES):
            phase = torch.full_like(band, index / (MOMENT_STAGES - 1))
            features = torch.cat((innovation.asinh(), anchor.asinh(), baseline.asinh(),
                                  peer.asinh(), current.asinh(), band, position, sigma, phase), dim=-1)
            embedding = self.moments(features)
            raw = self.covariances(embedding)
            noise = covariance(raw[..., :MOMENT_SIZE], .04) * .25
            residual = covariance(raw[..., MOMENT_SIZE:2 * MOMENT_SIZE], .04) * .08
            if self.crossed:
                diagonal, dense = self.transfer(embedding).split((DIMENSION, DIMENSION ** 2), dim=-1)
                transfer = 1.25 * diagonal.tanh().diag_embed()
                transfer = transfer + .75 * dense.tanh().reshape_as(transfer) / DIMENSION ** .5
            else:
                transfer = raw.new_zeros(())
            signal, estimated_noise = solve(innovation, mean, noise, residual, transfer)
            stages.append(Step(signal, estimated_noise, mean, noise, residual, transfer))
            current = signal
        return tuple(stages)

    def forward(self, inputs, nominal, origin):
        observed, anchor, base, old, radius, active = inputs
        carrier, sigma = carrier_frame(observed, base, self.chirp)
        reference = base + nominal
        aligned = (observed - reference).reshape_as(carrier) * carrier.conj() / sigma
        innovation, layout = analyze(aligned)
        coordinates = Coordinates(carrier, sigma, layout)
        anchor_field = coordinates.analysis(anchor - reference)
        baseline = coordinates.analysis(reference)
        band = torch.cat(tuple(torch.full((n,), index / (len(layout) - 1),
                                          device=base.device, dtype=base.real.dtype)
                               for index, n in enumerate(layout)))
        position = torch.cat(tuple(torch.linspace(-1., 1., n, device=base.device, dtype=base.real.dtype)
                                   for n in layout))
        shape = (*innovation.shape[:-1], 1)
        stages = self.posterior(innovation, anchor_field, baseline, band[:, None].expand(shape),
                                position[:, None].expand(shape), sigma[..., None].log().expand(shape))
        first, final = (coordinates.synthesis(stages[index].signal) for index in (0, -1))
        ray = nominal - origin
        matched_first = redirect_edit(ray + first, origin, nominal, base, old, radius, active)
        matched_final = redirect_edit(ray + final, origin, nominal, base, old, radius, active)
        native_final = realize_edit(nominal + final, base, old, radius, active)
        return (nominal, matched_first, matched_final, native_final), stages, coordinates
