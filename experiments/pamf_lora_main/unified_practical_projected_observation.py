"""Two native restoration stages with a downweighted gain/phase/image subspace."""

import copy
import math
from typing import NamedTuple

import torch
from torch import nn

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_lora_main.unified_practical_two_stage import SpectralPriorGuide
from experiments.pamf_r46_cuda_graph.program import StaticAction
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_reception_restore.models import Core
from experiments.pamf_restoration.models import complex_iq, pair


ARMS = ('plain_relative', 'discounted_observation')
DISCOUNT = .90
EDIT_LIMIT = .12
WIDTHS = (16, 24, 32, 48)


def inner(left, right):
    return (left.conj() * right).mean(-1, keepdim=True)


def unit_column(value, *, floor):
    size = inner(value, value).real.clamp_min(0.).sqrt()
    column = value / size.clamp_min(floor)
    return torch.where(size >= floor, column, 0.)


class DiscountedObservation:
    """Apply the square root of a positive measurement precision to a real-linear action."""

    def __init__(self, action, response):
        self.action = action
        self.direct = unit_column(response, floor=1.e-6)
        image = self.direct.conj()
        image = image - self.direct * inner(self.direct, image)
        self.image = unit_column(image, floor=1.e-3)

    def weight(self, value):
        supported = self.direct * inner(self.direct, value) + self.image * inner(self.image, value)
        return value - (1. - math.sqrt(1. - DISCOUNT)) * supported

    def __call__(self, value):
        return self.weight(self.action(value))

    def adjoint(self, value):
        return self.action.adjoint(self.weight(value))


class ObservationContext(NamedTuple):
    observed: torch.Tensor
    reference: torch.Tensor
    alternate: torch.Tensor
    scale: torch.Tensor
    kernel: torch.Tensor
    main: torch.Tensor
    image: torch.Tensor
    sigma: torch.Tensor

    def action(self):
        return StaticAction(self.kernel, self.main, self.image)


def observation_context(measurement, strong, other):
    action = measurement.action
    return ObservationContext(measurement.normalized, strong, other / measurement.scale, measurement.scale,
                              action.kernel, action.main, action.image, measurement.sigma)


def response_power(action, anchor, response):
    response_energy = rms(response).square() / rms(anchor).square()
    coefficient_energy = (action.main.abs().square() + action.image.abs().square()).mean(-1, keepdim=True)
    kernel_energy = action.kernel.abs().square().sum(-1, keepdim=True)
    return torch.maximum(response_energy, coefficient_energy * kernel_energy).clamp_min(1.e-8)


def solve_displacement(action, proposal, power):
    """Two CG steps for (I + A* A / power) displacement = proposal."""
    # The power-normalized Hessian has a diagonal near two. A proposal-based
    # start also preserves the training gradient when every initial edit is zero.
    initial = .5 * proposal
    residual = -action.adjoint(action(initial))
    return reused_map(action, proposal, initial, SCALE**2 * power, residual)


class CorrectionPrior(nn.Module):
    def __init__(self):
        super().__init__()
        self.temporal = Core(incoming=11, widths=WIDTHS)
        self.spectral = SpectralPriorGuide()

    def forward(self, context, anchor, current, adjoint, noise, scale, other_spectrum, observed_spectrum):
        innovation = adjoint / rms(adjoint).clamp_min(.01)
        log_noise = noise.expand(-1, 1, current.shape[-1])
        features = torch.cat((pair(context.observed), pair(anchor), pair(context.alternate),
                              pair(current), pair(innovation), log_noise), dim=1)
        temporal = SCALE * scale * complex_iq(self.temporal(features))
        spectral = self.spectral(current, other_spectrum, observed_spectrum, adjoint, scale[:, None], noise)
        return temporal + spectral


class NativeProjectedObservation(nn.Module):
    """Preserve the native strong waveform and learn two bounded displacement priors."""

    def __init__(self, backbone, anchor):
        super().__init__()
        if anchor not in (1, 2):
            raise ValueError('Expected a source-fixed native anchor')
        self.packet = backbone.packet.eval().requires_grad_(False)
        self.physical = backbone.physical.eval().requires_grad_(False)
        self.register_buffer('local_reference', torch.tensor(anchor == 1))
        plain = nn.ModuleList(CorrectionPrior() for _ in range(2))
        self.priors = nn.ModuleDict({ARMS[0]: plain, ARMS[1]: copy.deepcopy(plain)})

    @torch.no_grad()
    def prepare_cached(self, raw, strong, other):
        frame = self.physical.prepare_coarse(raw)
        measurement = self.physical.measure(frame, reuse_innovation=True)
        return observation_context(measurement, strong, other)

    @torch.no_grad()
    def prepare(self, raw):
        local, _ = self.packet(raw, static_band=True)
        frame = self.physical.prepare_coarse(raw)
        posterior, measurement, valid = self.physical.solve_prepared(frame, reuse_innovation=True)
        strong = torch.where(self.local_reference, local, posterior)
        other = torch.where(self.local_reference, posterior, local)
        return observation_context(measurement, strong, other), valid

    def render(self, context, arm, *, action=None, response=None):
        anchor = context.reference / context.scale
        action = context.action() if action is None else action
        response = action(anchor) if response is None else response
        power = response_power(action, anchor, response)
        effective = DiscountedObservation(action, response) if arm == ARMS[1] else action
        noise = ((context.sigma[:, None] / power).log().clamp(-16., 6.) / 8.)[:, :, None]
        scale = rms(anchor)
        priors = self.priors[arm]
        other_spectrum = priors[0].spectral.spectrum(context.alternate)
        observed_spectrum = priors[0].spectral.spectrum(context.observed)
        edit = torch.zeros_like(anchor)
        predicted = response
        for index, prior in enumerate(priors):
            residual = context.observed - predicted
            if arm == ARMS[1]:
                residual = effective.weight(residual)
            adjoint = effective.adjoint(residual)
            proposal = prior(context, anchor, anchor + edit, adjoint, noise, scale, other_spectrum, observed_spectrum)
            edit = edit + solve_displacement(effective, proposal, power)
            edit = edit * (EDIT_LIMIT * scale / rms(edit)).clamp_max(1.)
            if index == 0:
                predicted = action(anchor + edit)
        return context.reference + context.scale * edit

    def readouts(self, context):
        action = context.action()
        response = action(context.reference / context.scale)
        return tuple(self.render(context, arm, action=action, response=response) for arm in ARMS)

    def forward(self, received, arm=ARMS[1]):
        validate_native_iq(received)
        if arm not in ARMS:
            raise ValueError('Expected a registered measurement precision')
        paired = received.ndim == 3
        context, valid = self.prepare(complex_iq(received) if paired else received)
        restored = self.render(context, arm)
        if not bool(valid & restored.isfinite().all()):
            raise FloatingPointError('Invalid native displacement restoration')
        return pair(restored) if paired else restored
