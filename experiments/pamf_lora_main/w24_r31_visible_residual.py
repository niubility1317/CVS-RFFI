"""Restore the full measured W24 residual with a constrained native inverse."""

import torch
from torch import nn

from .w24_observation_residual import chirp_shape
from .w24_r31_aperture_fusion import REGIONS, aperture_axis
from .w24_r31_consensus import iq_fields
from .w24_r31_delta_phase import rotate_on_cap
from .w24_r31_fixed_dose import inner_real
from .w24_r31_native_unroll import JointTemporalPrior


VISIBLE_ARM = 'native_visible_residual'
VISIBLE_NOISE_ARM = 'native_visible_noise'
VISIBLE_RUNS = {
    VISIBLE_ARM: '20261209-phase1-lora-dura-r31-visible-residual-s2026120773-r01',
    VISIBLE_NOISE_ARM: '20261209-phase1-lora-dura-r31-visible-noise-s2026120773-r01',
}
VISIBLE_GPUS = {VISIBLE_ARM: [3], VISIBLE_NOISE_ARM: [4]}
VISIBLE_MODES = ('nominal', 'r188_first_matched', 'visible_full', 'visible_half')
GENERIC_ARM = 'native_visible_generic'
GUARD_ARM = 'native_visible_margin_guard'
CONTINUE_GUARD_ARM = 'native_visible_guard_continued'
COORDINATE_ARM = 'native_visible_signed_coordinates'
CALIBRATION_ARMS = (CONTINUE_GUARD_ARM, COORDINATE_ARM)
TASK_VISIBLE_RUNS = {
    GENERIC_ARM: '20261209-phase1-lora-dura-r31-visible-generic-s2026120773-r01',
    GUARD_ARM: '20261209-phase1-lora-dura-r31-visible-margin-guard-s2026120773-r01',
    CONTINUE_GUARD_ARM: '20261209-phase1-lora-dura-r31-visible-guard-continued-s2026120773-r01',
    COORDINATE_ARM: '20261209-phase1-lora-dura-r31-visible-signed-coordinates-s2026120773-r01',
}
TASK_VISIBLE_GPUS = {GENERIC_ARM: [3], GUARD_ARM: [4], CONTINUE_GUARD_ARM: [3], COORDINATE_ARM: [4]}
LIFT_STEPS = 6
LIFT_RIDGE = .0625
MAX_TANGENT = 1.75


def tangent_projection(wave, base, ray):
    """Remove the per-chirp complex gain and the packet's real dose direction."""
    wave = chirp_shape(wave, base)
    return wave - ray * (inner_real(ray, wave) / ray.abs().square().sum(-1, keepdim=True).clamp_min(1e-12))


def visible_lift(metric, measurement, base, ray):
    """Solve for a small gain- and dose-neutral native change producing the request."""
    change = torch.zeros_like(base)
    for _ in range(LIFT_STEPS):
        mismatch = measurement - metric(change)
        adjoint = tangent_projection(metric.adjoint(mismatch), base, ray)
        change = change + metric.step * (adjoint - LIFT_RIDGE * change)
    return change


def visible_rotation(inputs, legacy, origin, tangent):
    return rotate_on_cap(inputs, legacy, origin, tangent, maximum_tangent=MAX_TANGENT)


@torch.no_grad()
def visible_teacher(metric, inputs, legacy, origin, exact):
    """Compare reachable angles toward the exact simulated IQ on the original sphere."""
    request = metric(exact - legacy)
    tangent = visible_lift(metric, request, inputs[2], legacy - origin)
    best, cost = legacy, metric.objective(legacy, exact)
    selected = torch.zeros_like(request)
    for fraction in (1., .5, .25):
        trial = visible_rotation(inputs, legacy, origin, fraction * tangent)
        next_cost = metric.objective(trial, exact)
        improved = next_cost < cost
        selected = torch.where(improved[:, None, None], fraction * request, selected)
        best = torch.where(improved[:, None], trial, best)
        cost = torch.minimum(cost, next_cost)
    return selected, best


class VisibleResidual(nn.Module):
    """Predict complex center and edge requests from the single observed packet."""

    def __init__(self):
        super().__init__()
        self.field = JointTemporalPrior(channels=15)
        nn.init.zeros_(self.field.direct.weight)
        nn.init.zeros_(self.field.direct.bias)

    def forward(self, metric, inputs, origin, start):
        observed, anchor, base, _, _, _ = inputs
        recovered = base + start.legacy
        axis = aperture_axis(metric, start.carrier)

        def align(value):
            return metric(value) * axis.conj() / start.sigma

        innovation = align(observed - recovered)
        peers = (innovation.sum(dim=1, keepdim=True) - innovation) / (innovation.shape[1] - 1)
        features = iq_fields(innovation, align(anchor - recovered), align(recovered),
                             align(start.legacy - origin), align(start.first), peers)
        requests = []
        for region, (field, local_innovation) in enumerate(zip(features.split(REGIONS, -1),
                                                               innovation.split(REGIONS, -1), strict=True)):
            level = start.sigma.log().expand_as(local_innovation.real)
            position = torch.linspace(-1., 1., field.shape[-1], device=field.device).expand_as(level)
            flags = torch.stack((level, position, torch.full_like(level, region - 1.)), dim=2)
            direct_i, direct_q, gain_i, gain_q = self.field(torch.cat((field, flags), dim=2)).tanh().unbind(2)
            requests.append(torch.complex(direct_i, direct_q) + .5 * torch.complex(gain_i, gain_q) * local_innovation)
        return torch.cat(requests, dim=-1) * axis * start.sigma


def visible_readouts(network, metric, inputs, nominal, origin, start, *, all_outputs):
    request = network(metric, inputs, origin, start)
    tangent = visible_lift(metric, request, inputs[2], start.legacy - origin)
    full = visible_rotation(inputs, start.legacy, origin, tangent)
    if not all_outputs:
        return full, request
    half = visible_rotation(inputs, start.legacy, origin, .5 * tangent)
    return (nominal, start.legacy, full, half), request
