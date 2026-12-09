"""Project a frozen LoRa signal estimate in the actual W24 observation metric."""

import torch
from torch import nn

from .w24_observation_residual import CHIRP_POINTS
from .w24_r31_fixed_dose import redirect_edit
from .w24_r31_native_transfer import native_budget, realize_edit


WRITEBACK_ARM = 'native_aperture_writeback'
WRITEBACK_RUN = '20261209-phase1-lora-dura-r31-aperture-writeback-s2026120773-r01'
WRITEBACK_MODES = ('nominal', 'r188_first_matched', 'aperture_matched', 'aperture_native')
ITERATIONS = 12
RIDGE = .125


def error_energy(difference, response):
    return response.abs().square().sum(dim=(-2, -1)) + RIDGE * difference.abs().square().sum(-1)


class ApertureMetric(nn.Module):
    """The real linear W24 operator and its adjoint on complex native samples."""

    def __init__(self, aperture):
        super().__init__()
        for name in ('indices', 'taps', 'edges'):
            self.register_buffer(name, getattr(aperture, name).detach(), persistent=False)
        self.length = len(self.indices) * CHIRP_POINTS
        self.center_size = self.indices.shape[-2]
        weights = self.taps.expand_as(self.indices).abs()
        column_sum = self.taps.new_zeros(self.length)
        column_sum.index_add_(0, self.indices.flatten(), weights.flatten())
        column_sum.index_add_(0, self.edges.flatten(), torch.ones_like(self.edges, dtype=weights.dtype).flatten())
        row_bound = weights.sum(-1).amax().clamp_min(1.)
        self.register_buffer('step', (row_bound * column_sum.amax() + RIDGE).reciprocal(), persistent=False)

    def forward(self, wave):
        center = (wave[..., self.indices] * self.taps).sum(-1)
        return torch.cat((center, wave[..., self.edges]), dim=-1)

    def adjoint(self, value):
        center, edges = value[..., :self.center_size], value[..., self.center_size:]
        native = value.new_zeros((*value.shape[:-2], self.length))
        contributions = (center.unsqueeze(-1) * self.taps).flatten(-3)
        native.index_add_(-1, self.indices.flatten(), contributions)
        native.index_add_(-1, self.edges.flatten(), edges.flatten(-2))
        return native

    def objective(self, candidate, desired):
        difference = candidate - desired
        return error_energy(difference, self(difference))

    def project(self, desired, initial, inputs, nominal, origin, *, matched):
        """Take only feasible updates that improve the W24 plus native error."""
        _, _, base, old, radius, active = inputs
        current = initial
        difference = current - desired
        response = self(difference)
        cost = error_energy(difference, response)
        for _ in range(ITERATIONS):
            difference = current - desired
            gradient = self.adjoint(response) + RIDGE * difference
            proposal = current - self.step * gradient
            if matched:
                update = redirect_edit(proposal - origin, origin, nominal, base, old, radius, active)
            else:
                update = realize_edit(proposal, base, old, radius, active)
            next_difference = update - desired
            next_response = self(next_difference)
            next_cost = error_energy(next_difference, next_response)
            use_update = active & (next_cost <= cost)
            current = torch.where(use_update[:, None], update, current)
            response = torch.where(use_update[:, None, None], next_response, response)
            cost = torch.where(use_update, next_cost, cost)
        return current


def readouts(metric, inputs, nominal, origin, result):
    """Reuse stage one and compare dose-matched and native-budget writeback."""
    legacy, steps, coordinates = result
    _, _, base, old, radius, active = inputs
    desired = nominal + coordinates.synthesis(steps[0].signal)
    native_first = realize_edit(desired, base, old, radius, active)
    matched = metric.project(desired, legacy[1], inputs, nominal, origin, matched=True)
    native = metric.project(desired, native_first, inputs, nominal, origin, matched=False)
    return (legacy[0], legacy[1], matched, native), desired, native_first


class FrozenWriteback(nn.Module):
    def __init__(self, previous):
        super().__init__()
        self.previous = previous
        self.metric = ApertureMetric(previous.parent.parent.aperture)

    def forward(self, *terms):
        observed, _, anchor, removed, active = terms
        parent = self.previous.parent
        controls = parent.parent(*terms)
        base = controls[-2]
        old, radius = native_budget(base, anchor, removed)
        inputs = (observed, anchor, base, old, radius, active)
        nominal = parent.head.details(*inputs)
        result = self.previous.head(inputs, nominal.edit, nominal.origin)
        outputs, _, _ = readouts(self.metric, inputs, nominal.edit, nominal.origin, result)
        return (*controls, *(base + edit for edit in outputs))


def frozen_writeback(rt, contract):
    from .w24_r31_joint_moments import CROSSED_ARM
    from .w24_r31_joint_moments_fit import frozen_moments

    previous = frozen_moments(dict(rt, run_root=rt['writeback_parent'], r31_native_transfer=CROSSED_ARM), contract)
    return FrozenWriteback(previous).eval().requires_grad_(False)
