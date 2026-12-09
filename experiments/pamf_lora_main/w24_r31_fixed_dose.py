"""Redirect a frozen LoRa correction while retaining its native packet dose."""

from typing import NamedTuple

import torch
from torch import nn

from .w24_observation_residual import CHIRP_POINTS, chirp_shape
from .w24_r31_native_transfer import realize_edit
from .w24_r31_native_unroll import JointTemporalPrior
from .w24_r31_packet_spectral import PacketSpectralTransfer


FIXED_DOSE_ARMS = {'native_spectral_fixed_dose': False, 'native_spectral_fixed_dose_structure': True}
BIAS_MEAN_ARMS = {'native_spectral_bias_mean': 0., 'native_spectral_bias_mean_private': .25}
BIAS_SPLIT_ARMS = {'native_spectral_bias_direct': 'direct', 'native_spectral_bias_redraw': 'redraw',
                  **dict.fromkeys(BIAS_MEAN_ARMS, 'redraw_mean')}
FIXED_DOSE_OBJECTIVE = 'r163_native_fixed_dose_direction_v1'
BIAS_SPLIT_OBJECTIVE = 'r166_fixed_dose_bias_split_v1'
FIXED_DOSE_METRICS = ('fixed_dose_parent_w24_mse', 'fixed_dose_target_w24_mse', 'fixed_dose_parent_alignment',
                      'fixed_dose_alignment', 'fixed_dose_rms_delta')
EPS = 1e-8
COLLINEAR = 1e-4


def inner_real(left, right):
    return (left.conj() * right).real.sum(-1, keepdim=True)


def unit_or(wave, fallback, minimum=EPS):
    norm = wave.norm(dim=-1, keepdim=True)
    return torch.where(norm > minimum, wave / norm.clamp_min(minimum), fallback)


def redirect_increment(proposal, direction, center, radius):
    """Use the original increment's length and constrain the new endpoint to the ball."""
    dose = direction.norm(dim=-1, keepdim=True)
    previous_unit = direction / dose.clamp_min(EPS)
    requested = unit_or(proposal, previous_unit)

    # Fixing the incremental norm converts the ball constraint on the new
    # state into a bound on the real component along its starting state.
    distance = center.norm(dim=-1, keepdim=True)
    axis = center / distance.clamp_min(EPS)
    radial = inner_real(axis, requested)
    allowed = (radius[:, None].square() - distance.square() - dose.square())
    allowed = (allowed / (2. * distance * dose).clamp_min(EPS ** 2)).clamp(-1., 1.)
    allowed = allowed.to(radial.dtype)
    orthogonal = requested - radial * axis
    existing_orthogonal = previous_unit - inner_real(axis, previous_unit) * axis
    existing_tangent = unit_or(existing_orthogonal, torch.zeros_like(axis), COLLINEAR)
    tangent = unit_or(orthogonal, existing_tangent, COLLINEAR)
    squared = (1. - allowed.square()).clamp_min(0.)
    tangent_fraction = torch.where(squared > 0., squared.clamp_min(EPS ** 2).sqrt(), 0.)
    redirected = allowed * axis + tangent_fraction * tangent
    redirected = torch.where(tangent.norm(dim=-1, keepdim=True) > EPS, redirected, previous_unit)
    restrict = (distance > EPS) & (dose > EPS) & (radial > allowed)
    unit = torch.where(restrict, redirected, requested)
    return torch.where(dose > EPS, dose * unit, direction)


def redirect_edit(proposal, origin, previous, base, old, radius, active):
    """Find a direction on the fixed-dose sphere inside the existing native budget."""
    direction = previous - origin
    rotated = redirect_increment(chirp_shape(proposal, base), direction, old + origin, radius)
    dose = direction.norm(dim=-1, keepdim=True)
    edit = realize_edit(origin + rotated, base, old, radius, active)
    return torch.where((dose > EPS) & active[:, None], edit, previous)


def dose_seed(origin, center, radius, nominal, multiplier, fallback):
    """Place the requested dose on the feasible spherical cap before redirecting."""
    distance = center.norm(dim=-1, keepdim=True)
    dose = torch.minimum(multiplier * nominal, distance + radius[:, None])
    axis = center / distance.clamp_min(EPS)
    radial = (radius[:, None].square() - distance.square() - dose.square())
    radial = (radial / (2. * distance * dose).clamp_min(EPS ** 2)).clamp(-1., 0.).to(origin.real.dtype)
    tangent = (1. - radial.square()).clamp_min(0.).sqrt()
    unit = torch.where(distance > EPS, radial * axis + tangent * (1j * axis), fallback)
    return origin + dose.to(origin.real.dtype) * unit, dose


class FixedDoseReadout(NamedTuple):
    edit: torch.Tensor
    origin: torch.Tensor
    previous: torch.Tensor


class FixedDoseTransfer(nn.Module):
    """Learn a native IQ direction using fixed spectral estimates as observations."""

    def __init__(self):
        super().__init__()
        self.spectral = PacketSpectralTransfer().eval().requires_grad_(False)
        self.wave = JointTemporalPrior()
        self.register_buffer('position', torch.linspace(-1., 1., CHIRP_POINTS), persistent=False)

    def direction_features(self, observed, anchor, base, old, radius, active):
        with torch.no_grad():
            spectral = self.spectral
            result = spectral.rollout(observed, anchor, base, old, radius, active)
            origin, previous = result.origin, result.edits[-1]
            direction = previous - origin
            aligned = tuple(wave.unflatten(-1, (-1, CHIRP_POINTS)) * result.carrier.conj() / result.sigma
                            for wave in (result.reference, observed - result.reference, direction))
            discrepancy = spectral.frame.analysis(aligned[1]) - result.noise[-1]
            prior, cleaned = (spectral.frame.synthesis(value) for value in (result.prior[-1], discrepancy))
            waves = torch.stack((*aligned, prior, cleaned), dim=2)
            positions = self.position.expand_as(aligned[0].real)
            cues = torch.stack((positions, result.sigma.log().expand_as(positions),
                                aligned[0].abs().log1p(), aligned[2].abs().log1p()), dim=2)
            features = torch.cat((waves.real.asinh(), waves.imag.asinh(), cues), dim=2)
        return features, aligned[2], result.carrier, result.sigma, direction, origin, previous

    @staticmethod
    def native_estimate(fields, direction, carrier, sigma):
        real, imag, gain_real, gain_imag = fields.tanh().unbind(2)
        estimate = torch.complex(real, imag) + torch.complex(gain_real, gain_imag) * direction
        return (estimate * carrier * sigma).flatten(-2)

    def details(self, observed, anchor, base, old, radius, active):
        features, aligned, carrier, sigma, direction, origin, previous = self.direction_features(
            observed, anchor, base, old, radius, active)
        proposal = direction + self.native_estimate(self.wave(features), aligned, carrier, sigma)
        return FixedDoseReadout(redirect_edit(proposal, origin, previous, base, old, radius, active), origin, previous)

    def forward(self, observed, anchor, base, old, radius, active):
        return self.details(observed, anchor, base, old, radius, active).edit


class BiasSplitReadout(NamedTuple):
    edit: torch.Tensor
    origin: torch.Tensor
    previous: torch.Tensor
    stable: torch.Tensor


def correction_path(inputs, dilation):
    branch = nn.Sequential(
        nn.Conv1d(inputs, 32, 9, padding=4),
        nn.SiLU(),
        nn.Conv1d(32, 32, 9, dilation=dilation, padding=4 * dilation),
        nn.SiLU(),
        nn.Conv1d(32, 4, 1),
    )
    nn.init.zeros_(branch[-1].weight)
    nn.init.zeros_(branch[-1].bias)
    return branch


class BiasSplitTransfer(FixedDoseTransfer):
    """Separate packet-context bias and realization-specific corrections to R166."""

    def __init__(self):
        super().__init__()
        self.wave.eval().requires_grad_(False)
        self.stable = correction_path(28, dilation=8)
        self.private = correction_path(14, dilation=2)

    def proposals(self, observed, anchor, base, old, radius, active):
        return self.proposals_from_features(self.direction_features(observed, anchor, base, old, radius, active))

    def proposals_from_features(self, packets):
        features, aligned, carrier, sigma, direction, origin, previous = packets
        with torch.no_grad():
            parent = direction + self.native_estimate(self.wave(features), aligned, carrier, sigma)
        context = features.mean(dim=1, keepdim=True).expand_as(features)
        shared_fields = self.stable(torch.cat((features, context), dim=2).flatten(0, 1)).unflatten(0, features.shape[:2])
        local_fields = self.private(features.flatten(0, 1)).unflatten(0, features.shape[:2])
        shared = self.native_estimate(shared_fields, aligned, carrier, sigma)
        local = self.native_estimate(local_fields, aligned, carrier, sigma)
        # Only the stable teacher supervises the packet-context branch.
        return parent + shared.detach() + local, parent + shared, origin, previous

    def details(self, observed, anchor, base, old, radius, active):
        full, shared, origin, previous = self.proposals(observed, anchor, base, old, radius, active)
        edit = redirect_edit(full, origin, previous, base, old, radius, active)
        stable = redirect_edit(shared, origin, previous, base, old, radius, active)
        return BiasSplitReadout(edit, origin, previous, stable)

    def forward(self, observed, anchor, base, old, radius, active):
        full, _, origin, previous = self.proposals(observed, anchor, base, old, radius, active)
        return redirect_edit(full, origin, previous, base, old, radius, active)


def bias_mean_recipe(arm):
    if arm in BIAS_MEAN_ARMS:
        return dict(redraw_count=8, private_weight=BIAS_MEAN_ARMS[arm])
    return None


def stable_bias_targets(targets, restored, scales, *, physical_peers=()):
    """Subtract independent-view restoration in the current view's normalization."""
    physical = restored * scales
    other = physical.flip(dims=(1,))
    if physical_peers:
        other = (other + sum(physical_peers)[:, None]) / (len(physical_peers) + 1)
    return targets + (physical - other) / scales


def fixed_dose_teacher(output, inputs, teacher):
    _, _, base, old, radius, active = inputs
    return redirect_edit(teacher - output.origin, output.origin, output.previous, base, old, radius, active)
