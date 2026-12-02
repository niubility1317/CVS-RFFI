"""One phase-preserving real-gain step measured in the R07 observation."""

import torch

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main.dura_real_gain_echo_identity import CLEAN_TRUST_LIMIT, FULL_TRUST


BANDS = 32
MAX_GAIN_EDIT = .12
BAND_FLOOR = .05


def same_phase_direction(anchor, innovation):
    spectrum = torch.fft.fft(anchor, norm='ortho')
    gradient = torch.fft.fft(innovation, norm='ortho')
    power = spectrum.abs().square().unflatten(-1, (BANDS, -1)).mean(-1)
    gradient_component = (spectrum.conj() * gradient).real.unflatten(-1, (BANDS, -1)).mean(-1)
    floor = BAND_FLOOR * power.mean(-1, keepdim=True).clamp_min(1e-10)
    gain = (gradient_component / (power + floor)).clamp(-MAX_GAIN_EDIT, MAX_GAIN_EDIT)
    gain = gain.repeat_interleave(anchor.shape[-1] // BANDS, dim=-1)
    return torch.fft.ifft(spectrum * gain, norm='ortho')


def accepted_step(residual, prediction_change, direction, sigma):
    """Use at most the optimal regularized step of either interleaved group."""
    overlap = (residual.conj() * prediction_change).real.unflatten(-1, (-1, 2)).sum(-2)
    curvature = prediction_change.abs().square().unflatten(-1, (-1, 2)).sum(-2)
    penalty = sigma[:, None] * direction.abs().square().sum(-1, keepdim=True) / (2. * SCALE**2)
    return (overlap / (curvature + penalty).clamp_min(1e-10)).amin(-1, keepdim=True).clamp(0., 1.)


def phase_map_step(anchor, observed, action, sigma, amount):
    residual = observed - action(anchor)
    delta = same_phase_direction(anchor, action.adjoint(residual))
    coefficient = accepted_step(residual, action(delta), delta, sigma)
    return amount * coefficient * delta


class PhasePreservingMAPStep:
    def refine_output(self, output, local, scale, observed, action, sigma, trust, *, trace):
        base, detail = super().refine_output(output, local, scale, observed, action, sigma, trust, trace=trace)
        amount = ((trust.squeeze(-1) - CLEAN_TRUST_LIMIT) / (FULL_TRUST - CLEAN_TRUST_LIMIT)).clamp(0., 1.)
        delta = phase_map_step(base / scale, observed, action, sigma, amount)
        return base + scale * delta, detail
