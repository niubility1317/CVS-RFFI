"""Packetwise physical data-consistency solve with phase-locked real gains."""

import torch


def phase_locked_solve(observed, anchor, action, *, width, steps=4):
    """Minimize a fixed regularized physical residual over bounded real gains.

    `action` is the packetwise complex channel operator and exposes `adjoint`.
    All scales are derived from the individual received packet and anchor.
    """
    if (observed.ndim != 2 or observed.shape != anchor.shape or
            observed.shape[-1] != 8 * width or not observed.is_complex() or not anchor.is_complex()):
        raise ValueError('Expected matching complex packets in eight equal frequency blocks')
    spectrum = torch.fft.fft(anchor.reshape(-1, 8, width), dim=-1, norm='ortho')
    penalty = .01 * spectrum.abs().square().mean((1, 2)).clamp_min(1e-12)
    gain = torch.ones_like(spectrum.real)

    def waveform(g):
        return torch.fft.ifft(spectrum * g, dim=-1, norm='ortho').reshape_as(anchor)

    def objective(g, residual):
        return (residual.abs().square().sum(-1) +
                penalty * (g - 1.).square().sum((1, 2)))

    for _ in range(steps):
        residual = action(waveform(gain)) - observed
        adjoint = action.adjoint(residual)
        gradient = (spectrum.conj() * torch.fft.fft(adjoint.reshape(-1, 8, width), dim=-1,
                                                    norm='ortho')).real
        gradient = gradient + penalty[:, None, None] * (gain - 1.)
        direction = waveform(gradient)
        curvature = action(direction).abs().square().sum(-1) + penalty * gradient.square().sum((1, 2))
        rate = gradient.square().sum((1, 2)) / curvature.clamp_min(1e-12)
        proposed = (gain - rate[:, None, None] * gradient).clamp(.75, 1.25)
        proposed_residual = action(waveform(proposed)) - observed
        accepted = objective(proposed, proposed_residual) <= objective(gain, residual)
        gain = torch.where(accepted[:, None, None], proposed, gain)
    result = waveform(gain)
    if not torch.isfinite(result).all():
        raise FloatingPointError('Nonfinite phase-locked physical solve')
    return result
