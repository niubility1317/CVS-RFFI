"""DURA observation solve restricted to positive real spectral gains."""

import torch
from torch import nn

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_action_restore.operators import real_dot
from experiments.pamf_lora_main.dura_real_gain_stage_conditioning import ROUTING
from experiments.pamf_lora_main.dura_real_gain_unified_spectral_precision import rms
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_restoration.models import complex_iq, pair


BANDS = 16
LIMIT = .20
STAGES = 2
CG_STEPS = 3
PAIR_WEIGHT = .35


def band_spectrum(wave):
    return torch.fft.fft(wave, norm='ortho').unflatten(-1, (BANDS, -1))


def gain_wave(spectrum, gain):
    return torch.fft.ifft((spectrum * gain.unsqueeze(-1)).flatten(-2), norm='ortho')


def gain_adjoint(spectrum, wave):
    return (spectrum.conj() * band_spectrum(wave)).real.sum(-1)


def solve_gains(action, spectrum, residual, variance):
    """Solve the positive definite MAP system on the real band coefficients."""
    power = spectrum.abs().square().sum(-1)
    floor = power.mean(-1, keepdim=True).clamp_min(1e-8) * .02
    penalty = (power + floor) * (variance[:, None] / SCALE**2)
    error = gain_adjoint(spectrum, action.adjoint(residual))
    direction = error
    squared = error.square().sum(-1, keepdim=True)
    gain = torch.zeros_like(error)
    for step in range(CG_STEPS):
        normal = gain_adjoint(spectrum, action.adjoint(action(gain_wave(spectrum, direction))))
        normal = normal + penalty * direction
        alpha = squared / (direction * normal).sum(-1, keepdim=True).clamp_min(1e-20)
        gain = gain + alpha * direction
        if step + 1 < CG_STEPS:
            error = error - alpha * normal
            following = error.square().sum(-1, keepdim=True)
            direction = error + following / squared.clamp_min(1e-20) * direction
            squared = following
    return gain.clamp(-LIMIT, LIMIT)


def paired_statistics(left, right, target_left, target_right, clean):
    """Fit nonnegative band shrinkage on two views of each legal source packet."""
    delta = left - right
    numerator = (left.conj() * target_left + right.conj() * target_right
                 + PAIR_WEIGHT * delta.conj() * (target_left - target_right)).real
    denominator = (left.abs().square() + right.abs().square() + PAIR_WEIGHT * delta.abs().square()
                   + 2. * clean.abs().square())
    return numerator.sum((0, 2)), denominator.sum((0, 2))


class RadialMAPRecovery(nn.Module):
    def __init__(self, original, anchor):
        super().__init__()
        original.eval().requires_grad_(False)
        if anchor not in ('real_gain', 'posterior'):
            raise ValueError('Expected the registered native anchor')
        self.packet = original.packet
        physical = original.physical
        self.coarse, self.estimator = physical.coarse, physical.estimator
        self.priors = None if anchor == 'real_gain' else physical.priors[:STAGES]
        if self.priors is not None and len(self.priors) != STAGES:
            raise ValueError('Expected two inherited R17 stages')
        self.register_buffer('scale_exponent', torch.as_tensor(physical.scale_exponent).detach().clone())
        self.register_buffer('variance_from_minimum', torch.as_tensor(physical.variance_from_minimum).detach().clone())
        self.register_buffer('shrinkage', torch.zeros(BANDS))
        self.register_buffer('clean_limit', torch.zeros(()))
        self.register_buffer('width', torch.ones(()))

    def observation(self, raw):
        scale = rms(raw).pow(self.scale_exponent)
        observed = raw / scale
        received = pair(observed)
        coarse = self.coarse(received)
        action, variance = self.estimator(received, coarse, variance_from_minimum=self.variance_from_minimum)
        severity = (variance / observed.abs().square().mean(-1).clamp_min(1e-10)).log()
        return scale, observed, received, coarse, action, variance, severity

    def source_severity(self, raw):
        return self.observation(raw)[-1]

    def base_wave(self, observed, received, coarse, local, action, variance):
        if self.priors is None:
            return local
        current = complex_iq(coarse)
        noise = variance.log().clamp(-16., 4.)[:, None, None].expand(-1, 1, current.shape[-1]) / 8.
        for prior in self.priors:
            innovation = action.adjoint(observed - action(current))
            feature = pair(innovation)
            feature = feature / (feature.square().mean((1, 2), keepdim=True) + 1e-6).sqrt()
            center = complex_iq(coarse + SCALE * prior(torch.cat((received, coarse, pair(current), feature, noise), dim=1)))
            current = reused_map(action, center, current, variance[:, None], innovation)
        return current

    def evidence(self, raw):
        scale, observed, received, coarse, action, variance, severity = self.observation(raw)
        local, _ = self.packet(raw)
        anchor = self.base_wave(observed, received, coarse, local / scale, action, variance)
        residual = observed - action(anchor)
        spectrum = band_spectrum(anchor)
        activation = ((severity - self.clean_limit) / self.width).clamp(0., 1.)
        gain = solve_gains(action, spectrum, residual, variance) * activation[:, None]
        native_anchor = local if self.priors is None else scale * anchor
        return native_anchor, local, scale, action, residual, spectrum, gain

    def recover(self, raw):
        anchor, local, scale, action, residual, spectrum, gain = self.evidence(raw)
        delta = gain_wave(spectrum, gain * self.shrinkage)
        change = action(delta)
        dose = (real_dot(residual, change) / real_dot(change, change).clamp_min(1e-12)).clamp(0., 1.)
        return anchor + scale * dose[:, None] * delta, local, anchor, dose[:, None]

    def forward(self, received, *, return_parts=False, routing=ROUTING):
        paired = self.priors is not None
        if paired:
            if received.ndim != 3 or received.shape[1:] != (2, 256) or received.dtype != torch.float32:
                raise ValueError('Expected native float32 WiSig IQ [B,2,256]')
            received = complex_iq(received)
        elif received.ndim != 2 or received.shape[1:] != (8192,) or received.dtype != torch.complex64:
            raise ValueError('Expected native complex64 LoRa IQ [B,8192]')
        if not len(received) or routing != ROUTING:
            raise ValueError('Expected a nonempty registered native readout')
        output, local, anchor, dose = self.recover(received)
        waves = (output, local, anchor)
        if paired:
            waves = tuple(pair(wave) for wave in waves)
        return (*waves, dose) if return_parts else waves[0]
