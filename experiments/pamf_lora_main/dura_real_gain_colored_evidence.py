"""Frequency-dependent observation precision in a frozen-anchor DURA solve."""

from math import log

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_action_restore.operators import real_dot
from experiments.pamf_lora_main.dura_real_gain_local_phase import local_phase_match, project_local_edit
from experiments.pamf_lora_main.dura_real_gain_observation_increment import ObservationIncrement
from experiments.pamf_lora_main.dura_real_gain_unified_spectral_precision import rms, spectral_increment
from experiments.pamf_restoration.models import zero_output


BANDS = 32


def evidence_cg(action, observed_error, prior_shift, variance, spectral_delta=None):
    """Two CG steps for the likelihood-weighted correction around the current IQ."""
    weight = variance.reciprocal()

    def precision(value):
        if spectral_delta is not None:
            value = value + spectral_increment(value, spectral_delta)
        return weight * value

    residual = action.adjoint(precision(observed_error)) + prior_shift / SCALE**2
    direction = residual
    squared = real_dot(residual, residual)
    normal = action.adjoint(precision(action(direction))) + direction / SCALE**2
    alpha = squared / real_dot(direction, normal).clamp_min(1e-20)
    delta = alpha[:, None] * direction
    residual = residual - alpha[:, None] * normal
    following = real_dot(residual, residual)
    direction = residual + (following / squared.clamp_min(1e-20))[:, None] * direction
    normal = action.adjoint(precision(action(direction))) + direction / SCALE**2
    alpha = following / real_dot(direction, normal).clamp_min(1e-20)
    return delta + alpha[:, None] * direction


def band_power(spectrum):
    return F.adaptive_avg_pool1d(spectrum.abs().square(), BANDS)


class ColoredEvidenceRecovery(ObservationIncrement):
    """Hold the original solution fixed as a reference; fit only local spectral weights."""

    def __init__(self, source):
        super().__init__(source)
        self.priors.requires_grad_(False)
        self.evidence = nn.Sequential(
            nn.Conv1d(8, 24, 5, padding=2, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(24, 24, 3, padding=2, dilation=2, padding_mode='circular'), nn.SiLU(),
            zero_output(nn.Conv1d(24, 2, 1)),
        )

    @torch.no_grad()
    def observe(self, raw):
        context, action = super().observe(raw)
        base = super().refine(context, action)[1]
        return context._replace(anchor=base), action

    def coefficients(self, context, action):
        state = context.anchor / context.scale
        observed_error = context.observed - action(state)
        local_error = context.observed - action(context.local)
        local_shift = context.local - state
        inputs = torch.stack((context.observed, observed_error, local_error, state, local_shift), dim=1)
        spectrum = torch.fft.fftshift(torch.fft.fft(inputs, norm='ortho'), dim=-1)
        power = band_power(spectrum)
        relative = (power / power[:, :1].mean(-1, keepdim=True).clamp_min(1e-12)).log1p()
        first, second = spectrum[:, [1, 3]], spectrum[:, [2, 4]]
        cross = F.adaptive_avg_pool1d((first.conj() * second).real, BANDS)
        alignment = (cross / (power[:, [1, 3]] * power[:, [2, 4]]).clamp_min(1e-20).sqrt()).clamp(-1., 1.)
        log_noise = context.variance.reshape(len(state), 1, 1).log().clamp(-16., 4.).expand(-1, 1, BANDS) / 8.
        proposals = self.evidence(torch.cat((relative, alignment, log_noise), dim=1))
        gain, log_precision = F.interpolate(proposals, size=state.shape[-1], mode='linear',
                                            align_corners=False).tanh().unbind(1)
        ratio = torch.exp(log(2.) * log_precision)
        ratio = ratio / ratio.mean(-1, keepdim=True)
        gain = torch.fft.ifftshift(.35 * gain, dim=-1)
        return observed_error, spectral_increment(local_shift, gain), torch.fft.ifftshift(ratio, dim=-1)

    def solutions(self, context, action, *, include_color_only=False):
        error, shift, precision_ratio = self.coefficients(context, action)
        state = context.anchor / context.scale
        variance = context.variance.reshape(len(state), 1)
        no_shift = torch.zeros_like(shift)
        neutral = evidence_cg(action, error, no_shift, variance)

        def bounded(update):
            delta = (update - neutral) * context.strength
            limit = (.005 + .18 * context.strength) * rms(state)
            delta = delta * (limit / rms(delta)).clamp_max(1.)
            delta = project_local_edit(delta, state, preserve_phase=True)
            return context.anchor + context.scale * delta

        prior_only = evidence_cg(action, error, shift, variance)
        corrected = evidence_cg(action, error, shift, variance, precision_ratio - 1.)
        outputs = bounded(prior_only), bounded(corrected), context.anchor
        if include_color_only:
            outputs = (*outputs, bounded(evidence_cg(action, error, no_shift, variance, precision_ratio - 1.)))
        return outputs

    def refine(self, context, action):
        return self.solutions(context, action)


def paired_likelihood(model, context, clean):
    from experiments.pamf_action_restore.operators import Action

    action = Action(context.kernel, context.main, context.image)
    _, _, precision = model.coefficients(context, action)
    reference = clean.repeat(len(context.observed) // len(clean), 1) / context.scale
    reference = local_phase_match(reference, context.anchor / context.scale)
    residual = (context.observed - action(reference)).detach()
    residual_psd = torch.fft.fft(residual, norm='ortho').abs().square()
    variance = residual_psd.mean(-1, keepdim=True).clamp_min(1e-8)
    relative_psd = residual_psd / variance
    return .02 * (precision * relative_psd - precision.log()).mean()
