"""Measure local W24 structure without a learned classifier or embedding."""

import torch

from .w24_r31_aperture_complement import CENTER, EDGE


STRUCTURE_ARMS = {'native_phase_closure': 'phase', 'native_relative_envelope': 'envelope'}
STRUCTURE_METRICS = ('parent_phase_error', 'phase_error', 'parent_envelope_error', 'envelope_error')


def normalized_amplitude(wave):
    amplitude = wave.abs()
    return amplitude / amplitude.square().mean(-1, keepdim=True).clamp_min(1e-10).sqrt()


def phase_closure(wave, lag):
    """Remove the phase of any complex gain and affine carrier ramp."""
    frozen = wave.detach()
    amplitude = frozen.abs()
    scale = amplitude.square().mean(-1, keepdim=True).clamp_min(1e-10).sqrt()
    unit = torch.polar(torch.ones_like(amplitude), torch.angle(frozen))
    # Keep an exact unit phase in the value and bound its tangential derivative
    # near zero amplitude, where the ideal phase derivative is ill-conditioned.
    tangent = ((wave - frozen) * unit.conj()).imag / amplitude.clamp_min(.05 * scale)
    unit = unit + 1j * unit * torch.where(amplitude > 1e-12, tangent, 0.)
    return unit[..., :-2 * lag] * unit[..., 2 * lag:] * unit[..., lag:-lag].conj().square()


def envelope_difference(level, lag):
    """Relative log-amplitude change across a fixed sample spacing."""
    envelope = level.clamp_min(.05).log()
    return envelope[..., lag:] - envelope[..., :-lag]


def structure_error(estimate, reference, kind):
    """Compare only within contiguous regions at the same physical sample rate."""
    regions = (CENTER, EDGE, EDGE)
    weights = (.70, .15, .15)
    losses = []
    for current, expected, weight in zip(estimate.split(regions, -1), reference.split(regions, -1), weights, strict=True):
        current_level, expected_level = map(normalized_amplitude, (current, expected))
        region_losses = []
        for lag in ((1, 4, 16) if current.shape[-1] == CENTER else (1, 4)):
            if kind == 'phase':
                prediction, target = phase_closure(current, lag), phase_closure(expected, lag)
                level = torch.minimum(expected_level[..., :-2 * lag], expected_level[..., 2 * lag:])
                level = torch.minimum(level, expected_level[..., lag:-lag])
            else:
                prediction, target = envelope_difference(current_level, lag), envelope_difference(expected_level, lag)
                level = torch.minimum(expected_level[..., :-lag], expected_level[..., lag:])
            reliable = (level / .20).clamp(max=1.).square()
            error = (prediction - target).abs().square() * reliable
            region_losses.append(error.sum(dim=(-2, -1)) / reliable.sum(dim=(-2, -1)).clamp_min(1.))
        losses.append(weight * torch.stack(region_losses).mean(0))
    return torch.stack(losses).sum(0)


def relative_structure_loss(estimate, base, reference, kind):
    current_error = structure_error(estimate, reference, kind)
    initial_error = structure_error(base, reference, kind).detach()
    return torch.log1p(current_error / initial_error.clamp_min(.01))
