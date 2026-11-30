"""Validate a phase-preserving physical correction on held-out observation blocks."""

import math

import torch


def crossfit(anchor, observation, proposal, action, *, block, ridge=.02):
    """Return restored IQ and the accepted dose for each packet.

    All three waveforms use the same scale and coordinates. The action and
    direction may use the whole packet. Only the scalar dose is fitted on one
    group of observation samples and checked on the other group.
    """
    if (anchor.ndim != 2 or anchor.shape != observation.shape or anchor.shape != proposal.shape or
            not all(iq.is_complex() for iq in (anchor, observation, proposal))):
        raise ValueError('Matching batches of complex packet IQ required')
    if not isinstance(block, int) or block < 1 or anchor.shape[-1] < 2 * block or anchor.shape[-1] % (2 * block):
        raise ValueError('Packets must contain complete pairs of observation blocks')
    if not math.isfinite(ridge) or ridge < 0:
        raise ValueError('A finite nonnegative ridge is required')

    spectrum = torch.fft.fft(anchor, norm='ortho')
    edit = torch.fft.fft(proposal, norm='ortho') - spectrum
    power = spectrum.abs().square()
    tiny = torch.finfo(power.dtype).tiny
    floor = (1e-4 * power.mean(-1, keepdim=True)).clamp_min(tiny)
    gain_change = ((edit * spectrum.conj()).real / (power + floor)).clamp(-.4, .4)
    direction = torch.fft.ifft(spectrum * gain_change, norm='ortho')

    residual = observation - action(anchor)
    received_direction = action(direction)
    contributions = torch.stack(((residual.conj() * received_direction).real,
                                 received_direction.abs().square(), residual.abs().square()), dim=1)
    totals = contributions.reshape(len(anchor), 3, -1, 2, block).sum((2, 4))
    if not torch.isfinite(totals).all():
        raise FloatingPointError('Nonfinite physical correction statistics')
    correlation, energy, residual_energy = totals.unbind(1)
    fitted = (correlation / (energy + ridge * residual_energy).clamp_min(tiny)).clamp(0., 1.)
    opposite = fitted.flip(-1)
    # This quadratic is the reduction in squared residual on the validation fold.
    improvement = opposite * (2. * correlation - opposite * energy)
    accepted = ((energy > 0) & (improvement > 0)).all(-1)
    dose = torch.where(accepted, fitted.amin(-1), 0.)
    restored = torch.where(accepted[:, None], anchor + dose[:, None] * direction, anchor)
    return restored, dose
