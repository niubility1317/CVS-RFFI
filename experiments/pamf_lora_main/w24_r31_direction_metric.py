"""Estimate signed native LoRa corrections and measure reproducible W24 detail."""

from typing import NamedTuple

import torch
from torch import nn

from .w24_r31_aperture_complement import CENTER, EDGE
from .w24_r31_consensus import iq_fields
from .w24_r31_fixed_dose import redirect_edit
from .w24_r31_native_transfer import realize_edit
from .w24_r31_native_unroll import JointTemporalPrior


WAVE_ARM = 'native_direction_wave_metric'
REPEAT_ARM = 'native_direction_repeat_metric'
DIRECTION_METRIC_ARMS = {
    WAVE_ARM: '20261209-phase1-lora-dura-r31-direction-wave-metric-s2026120773-r01',
    REPEAT_ARM: '20261209-phase1-lora-dura-r31-direction-repeat-metric-s2026120773-r01',
}
DIRECTION_METRIC_MODES = ('nominal', 'r188_first_matched', 'learned_matched', 'learned_native')
DIRECTION_METRIC_OBJECTIVE = 'r188_direction_with_source_repeat_metric_v1'
IQ_BLOCK = 4
W24_BLOCKS = (CENTER + 2 * EDGE) // 2
ROOT_HALF = 2. ** -.5


class Start(NamedTuple):
    first: torch.Tensor
    legacy: torch.Tensor
    carrier: torch.Tensor
    sigma: torch.Tensor


def starting_state(prior, inputs, nominal, origin):
    legacy, stages, coordinates = prior(inputs, nominal, origin)
    return Start(coordinates.synthesis(stages[0].signal), legacy[1], coordinates.carrier, coordinates.sigma)


class DirectionRefinement(nn.Module):
    """Use local native evidence and other chirps to revise the first R188 correction."""

    def __init__(self):
        super().__init__()
        self.field = JointTemporalPrior(channels=14)
        nn.init.zeros_(self.field.direct.weight)
        nn.init.zeros_(self.field.direct.bias)

    def native_delta(self, inputs, nominal, origin, start):
        observed, anchor, base, _, _, _ = inputs
        first, _, carrier, sigma = start
        reference = base + nominal

        def align(wave):
            return wave.reshape_as(carrier) * carrier.conj() / sigma

        innovation = align(observed - reference)
        prior = align(first)
        peer = (prior.sum(1, keepdim=True) - prior) / (prior.shape[1] - 1)
        fields = iq_fields(innovation, prior, align(anchor - reference), align(reference), align(nominal - origin), peer)
        level = sigma.log().expand_as(innovation.real)
        position = torch.linspace(-1., 1., innovation.shape[-1], device=base.device).expand_as(level)
        features = torch.cat((fields, torch.stack((level, position), dim=2)), dim=2)
        i, q, a, b = self.field(features).tanh().unbind(2)
        delta = .5 * torch.complex(i, q) + .35 * torch.complex(a, b) * (innovation - prior)
        return (delta * carrier * sigma).flatten(-2)

    def forward(self, inputs, nominal, origin, start):
        _, _, base, old, radius, active = inputs
        estimate = nominal - origin + start.first + self.native_delta(inputs, nominal, origin, start)
        matched = redirect_edit(estimate, origin, nominal, base, old, radius, active)
        native = realize_edit(origin + estimate, base, old, radius, active)
        return nominal, start.legacy, matched, native


def wavelet_blocks(wave):
    """One center and two edge regions, each with two orthogonal Haar levels."""
    bands = []
    for region in wave.split((CENTER, EDGE, EDGE), dim=-1):
        for _ in range(2):
            even, odd = region[..., ::2], region[..., 1::2]
            bands.append((even - odd) * ROOT_HALF)
            region = (even + odd) * ROOT_HALF
        bands.append(region)
    real_pairs = (torch.view_as_real(band.contiguous()).reshape(*band.shape[:-1], -1, IQ_BLOCK) for band in bands)
    return torch.cat(tuple(real_pairs), dim=-2)


def aperture_frame(aperture, carrier):
    projected = aperture(carrier.flatten(-2))
    amplitude = projected.abs()
    return torch.where(amplitude > 1e-6, projected.conj() / amplitude.clamp_min(1e-6), 1.)


def repeat_metric(signal, noise):
    """Estimate a bounded block metric for details visible above independent noise."""
    identity = torch.eye(signal.shape[-1], device=signal.device, dtype=signal.dtype)
    signal = .5 * (signal + signal.mT)
    noise = .5 * (noise + noise.mT)
    # Weight local signal covariance by the inverse total uncertainty.
    # The shared floor bounds amplification for low-power blocks.
    power = (signal + noise).diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(0.)
    floor = .10 * power + .02 * power.mean().clamp_min(1e-7)
    inverse = torch.linalg.solve(signal + noise + floor[..., None, None] * identity, identity.expand_as(signal))
    kernel = inverse @ signal @ inverse.mT
    kernel = .5 * (kernel + kernel.mT)
    scale = kernel.diagonal(dim1=-2, dim2=-1).mean().clamp_min(1e-7)
    eigenvalues, basis = torch.linalg.eigh(kernel / scale)
    # Retain an ordinary IQ error term even where the calibration finds no detail.
    weights = .5 + .5 * eigenvalues.clamp(0., 5.)
    weights = (weights / weights.mean()).clamp(.25, 4.)
    return (basis * weights.unsqueeze(-2)) @ basis.mT


def weighted_error(aperture_error, frame, metric):
    blocks = wavelet_blocks(aperture_error * frame)
    transformed = (metric @ blocks.unsqueeze(-1)).squeeze(-1)
    return 2. * (blocks * transformed).mean(dim=(-3, -2, -1))
