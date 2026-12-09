"""Calibrate phase of the existing native DURA correction on its dose sphere."""

import torch
from torch import nn

from .w24_observation_residual import CHIRP_POINTS
from .w24_r31_aperture_writeback import RIDGE
from .w24_r31_fixed_dose import inner_real


PHASE_ARM = 'native_delta_phase_calibration'
PHASE_PREFERENCE_ARM = 'native_delta_phase_preference'
DELTA_PHASE_RUNS = {
    PHASE_ARM: '20261209-phase1-lora-dura-r31-delta-phase-calibration-s2026120773-r01',
    PHASE_PREFERENCE_ARM: '20261209-phase1-lora-dura-r31-delta-phase-preference-s2026120773-r01',
}
DELTA_PHASE_GPUS = {PHASE_ARM: [3], PHASE_PREFERENCE_ARM: [4]}
DELTA_PHASE_MODES = ('nominal', 'r188_first_matched', 'local_full', 'local_half')
WINDOWS = 4
AXES = 2 + 2 * WINDOWS
MAX_TANGENT = .65


def phase_basis(base, ray):
    """Ordered low-order phase tangents of the edit, in the native gain-null space."""
    base = base.unflatten(-1, (-1, CHIRP_POINTS))[:, :, None]
    ray = ray.reshape_as(base)
    t = torch.linspace(-1., 1., CHIRP_POINTS, dtype=base.real.dtype, device=base.device)
    positions = torch.linspace(-1., 1., WINDOWS, dtype=t.dtype, device=t.device)
    local = (t - positions[:, None]) * (WINDOWS - 1) / 2.
    envelope = .5 * (1. + torch.cos(torch.pi * local.clamp(-1., 1.)))
    profiles = torch.cat((t[None], t.abs()[None], envelope * local, envelope * local.abs()), dim=0)
    rows = 1j * ray * profiles
    gain = (base.conj() * rows).sum(-1, keepdim=True) / base.abs().square().sum(-1, keepdim=True).clamp_min(1e-12)
    rows = rows - gain * base
    radial = inner_real(ray, rows) / ray.abs().square().sum(-1, keepdim=True).clamp_min(1e-12)
    rows = rows - radial * ray
    rows = rows / rows.norm(dim=-1, keepdim=True).clamp_min(1e-7)
    gram = (rows @ rows.mH).real
    identity = torch.eye(AXES, dtype=gram.dtype, device=gram.device)
    lower = torch.linalg.cholesky(gram + .003 * identity)
    packed = torch.cat((rows.real, rows.imag), dim=-1)
    real, imag = torch.linalg.solve_triangular(lower, packed, upper=False).chunk(2, dim=-1)
    return torch.complex(real, imag)


def phase_coefficients(basis, wave):
    return inner_real(basis, wave.unflatten(-1, (-1, CHIRP_POINTS))[:, :, None]).squeeze(-1)


def phase_wave(basis, coefficients):
    return (basis * coefficients[..., None]).sum(dim=-2).flatten(-2)


def rotate_on_cap(inputs, legacy, origin, change, *, maximum_tangent=MAX_TANGENT):
    """Shorten an infeasible step in the same plane without redirecting it."""
    _, _, _, old, radius, active = inputs
    ray = legacy - origin
    dose = ray.norm(dim=-1, keepdim=True)
    change = change - ray * (inner_real(ray, change) / dose.square().clamp_min(1e-12))
    max_change = maximum_tangent * dose
    change = change * (max_change / change.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp_max(1.)
    center = origin + old
    # Keep the feasibility search outside the learned direction gradient.
    with torch.no_grad():
        projection = inner_real(center, ray)
        tilt = inner_real(center, change)
        energy = change.abs().square().sum(-1, keepdim=True)
        limit = .5 * (radius[:, None].square() - center.abs().square().sum(-1, keepdim=True) - dose.square())

        def feasible(multiplier):
            norm = (dose.square() + multiplier.square() * energy).sqrt().clamp_min(1e-8)
            return (projection + multiplier * tilt) * dose / norm <= limit

        low = torch.zeros_like(dose)
        high = torch.ones_like(dose)
        unrestricted = feasible(high)
        for _ in range(10):
            probe = .5 * (low + high)
            allowed = feasible(probe)
            low, high = torch.where(allowed, probe, low), torch.where(allowed, high, probe)
        scale = torch.where(unrestricted, 1., low)
    direction = ray + scale * change
    candidate = origin + direction * dose / direction.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    unchanged = (change.abs().amax(dim=-1, keepdim=True) == 0.) | (scale == 0.)
    candidate = torch.where(unchanged, legacy + (candidate - candidate.detach()), candidate)
    return torch.where(active[:, None], candidate, legacy)


def phase_probes(inputs, legacy, origin, basis, teacher_coefficients):
    """Construct opposite global phase perturbations using deployable rotations only."""
    dose = (legacy - origin).norm(dim=-1, keepdim=True)
    midpoint = phase_wave(basis, .4 * teacher_coefficients)
    probes = []
    for index in range(2):
        guide = basis[:, :, index].flatten(-2)
        step = .35 * dose * guide / guide.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        probes.append(tuple(rotate_on_cap(inputs, legacy, origin, midpoint + sign * step) for sign in (1., -1.)))
    return tuple(probes)


@torch.no_grad()
def phase_teacher(metric, inputs, legacy, origin, basis, exact):
    """Fit the simulator's exact IQ inside the reachable phase directions."""
    def weighted(wave):
        return metric.adjoint(metric(wave)) + RIDGE * wave

    def normal(value):
        return phase_coefficients(basis, weighted(phase_wave(basis, value))) + .025 * value

    residual = phase_coefficients(basis, weighted(exact - legacy))
    coefficients = torch.zeros_like(residual)
    direction = residual
    power = residual.square().sum(dim=(-2, -1), keepdim=True)
    for _ in range(8):
        response = normal(direction)
        step = power / (direction * response).sum(dim=(-2, -1), keepdim=True).clamp_min(1e-15)
        coefficients = coefficients + step * direction
        residual = residual - step * response
        next_power = residual.square().sum(dim=(-2, -1), keepdim=True)
        direction = residual + (next_power / power.clamp_min(1e-15)) * direction
        power = next_power
    maximum = MAX_TANGENT * (legacy - origin).norm(dim=-1, keepdim=True)
    requested = phase_wave(basis, coefficients).norm(dim=-1, keepdim=True)
    coefficients = coefficients * (maximum / requested.clamp_min(1e-8)).clamp_max(1.)[..., None]
    best = legacy
    best_coefficients = torch.zeros_like(coefficients)
    for fraction in (1., .5):
        trial_coefficients = fraction * coefficients
        trial = rotate_on_cap(inputs, legacy, origin, phase_wave(basis, trial_coefficients))
        improve = metric.objective(trial, exact) < metric.objective(best, exact)
        best = torch.where(improve[:, None], trial, best)
        best_coefficients = torch.where(improve[:, None, None], trial_coefficients, best_coefficients)
    return best_coefficients, best


class DeltaPhaseCalibrator(nn.Module):
    """Estimate the signed correction-phase coordinates from one received packet."""

    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(6 * AXES + 2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.norm = nn.LayerNorm(64)
        self.peer = nn.MultiheadAttention(64, 4, batch_first=True)
        self.output = nn.Linear(64, AXES)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, metric, inputs, origin, start, basis):
        observed, anchor, base, _, _, _ = inputs
        ray = start.legacy - origin
        innovation = observed - base - start.legacy
        anchor_gap = anchor - base - start.legacy
        cues = (innovation, 1j * innovation, anchor_gap, start.first,
                metric.adjoint(metric(innovation)), metric.adjoint(metric(anchor_gap)))
        dose = ray.unflatten(-1, (-1, CHIRP_POINTS)).norm(dim=-1, keepdim=True)
        sigma = start.sigma.expand_as(dose)
        scale = (dose + .5 * sigma).clamp_min(1e-6)
        probes = tuple((phase_coefficients(basis, value) / scale).asinh() for value in cues)
        features = self.local(torch.cat((*probes, sigma.clamp_min(1e-6).log(), scale.log()), dim=-1))
        normed = self.norm(features)
        shared, _ = self.peer(normed, normed, normed, need_weights=False)
        return .5 * scale * self.output(features + shared).tanh()
