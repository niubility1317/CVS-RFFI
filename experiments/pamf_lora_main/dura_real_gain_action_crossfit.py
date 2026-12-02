"""Fit and cross-check a short, widely linear correction to the packet's R07 action."""

import torch
from torch.nn import functional as F

from experiments.pamf_lora_main.dura_real_gain_lifted_detail import LiftedRecovery
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_restoration.models import complex_iq


TAPS = (-2, 0, 2)
TILES = 16
RIDGE = .20
ACTION_LIMIT = .18
EDIT_LIMIT = .08


def lag(signal, offset):
    if offset > 0:
        return F.pad(signal[..., :-offset], (offset, 0))
    if offset < 0:
        return F.pad(signal[..., -offset:], (0, -offset))
    return signal


def design(signal):
    return torch.stack([lag(value, delay) for value in (signal, signal.conj()) for delay in TAPS], dim=-1)


def regress(inputs, residual):
    gram = inputs.mH @ inputs
    ridge = RIDGE * gram.diagonal(dim1=-2, dim2=-1).real.mean(-1).clamp_min(1e-8)
    penalty = ridge[:, None, None] * torch.eye(gram.shape[-1], device=gram.device, dtype=gram.dtype)
    return torch.linalg.solve(gram + penalty, (inputs.mH @ residual.unsqueeze(-1))).squeeze(-1)


def held_step(inputs, residual, coefficients):
    predicted = (inputs @ coefficients.unsqueeze(-1)).squeeze(-1)
    num = (residual.conj() * predicted).real.sum(-1)
    den = predicted.abs().square().sum(-1).clamp_min(1e-12)
    return (num / den).clamp(0., 1.)


def crossfit_action(reference, residual):
    width = reference.shape[-1] // TILES
    basis = design(reference).unflatten(1, (TILES, width))
    stack = residual.unflatten(1, (TILES, width))
    left, right = (basis[:, i::2].flatten(1, 2) for i in range(2))
    err_left, err_right = (stack[:, i::2].flatten(1, 2) for i in range(2))
    fitted_left, fitted_right = regress(left, err_left), regress(right, err_right)
    average = .5 * (fitted_left + fitted_right)
    safe = torch.minimum(held_step(left, err_left, fitted_right), held_step(right, err_right, fitted_left))
    safe = torch.minimum(safe, torch.minimum(held_step(left, err_left, average), held_step(right, err_right, average)))
    bounded = (ACTION_LIMIT / average.abs().sum(-1).clamp_min(1e-12)).clamp_max(1.)
    return average * (safe * bounded)[:, None]


class CorrectedAction:
    """Compose the fixed R07 action with a short observation-domain operator."""
    def __init__(self, fixed, coefficients):
        self.fixed = fixed
        self.direct, self.image = coefficients.chunk(2, dim=-1)

    def update(self, signal):
        parts = zip(TAPS, self.direct.unbind(1), self.image.unbind(1), strict=True)
        return sum(a[:, None] * lag(signal, delay) + b[:, None] * lag(signal.conj(), delay)
                   for delay,a,b in parts)

    def __call__(self, wave):
        measured = self.fixed(wave)
        return measured + self.update(measured)

    def adjoint(self, residual):
        parts = zip(TAPS, self.direct.unbind(1), self.image.unbind(1), strict=True)
        correction = sum(lag(a.conj()[:, None] * residual + b[:, None] * residual.conj(), -delay)
                         for delay,a,b in parts)
        return self.fixed.adjoint(residual + correction)


def radial_component(anchor, delta):
    spectrum, edit = torch.fft.fft(torch.stack((anchor, delta), dim=1), norm='ortho').unbind(1)
    fraction = ((spectrum.conj() * edit).real / spectrum.abs().square().clamp_min(1e-8)).clamp(-.12, .12)
    return torch.fft.ifft(spectrum * fraction, norm='ortho')


def paired_fit_stats(left, right, target_left, target_right):
    change, target_change = left - right, target_left - target_right
    dot = (left.conj()*target_left + right.conj()*target_right + .35*change.conj()*target_change).real.mean(-1)
    power = (left.abs().square() + right.abs().square() + .35*change.abs().square()).mean(-1)
    return dot.sum(), power.sum()


class CrossfitActionRecovery(LiftedRecovery):
    def __init__(self, original, anchor):
        super().__init__(original, anchor)
        self.register_buffer('action_shrinkage', torch.zeros(()))

    def packet_state(self, raw):
        scale, observed, received, coarse, action, sigma, severity = self.observation(raw)
        local, _ = self.packet(raw)
        anchor = local if self.priors is None else scale * self.posterior(observed, received, coarse, action, sigma)
        reference = .5 * (action(local / scale) + action(complex_iq(coarse)))
        coefficients = crossfit_action(reference, observed-reference)
        return scale, observed, coarse, action, sigma, severity, local, anchor, coefficients

    def source_cues(self, raw, clean):
        scale, observed, coarse, action, sigma, severity, local, anchor, coefficients = self.packet_state(raw)
        innovation = scale * action.adjoint(observed - action(anchor / scale))
        features, anchor, factor, limit, _ = self.detail_cues(raw, local, anchor, scale*complex_iq(coarse), innovation, severity)
        forecast = action(clean / scale)
        delta = CorrectedAction(action, coefficients).update(forecast)
        normalization = observed.abs().square().mean(-1, keepdim=True).clamp_min(1e-8).rsqrt()
        return (features,anchor,factor,limit), delta*normalization, (observed-forecast)*normalization

    def recover(self, raw):
        scale, observed, coarse, action, sigma, severity, local, anchor, coefficients = self.packet_state(raw)
        normalized = anchor / scale
        old_innovation = action.adjoint(observed-action(normalized))
        features, anchor, factor, limit, _ = self.detail_cues(raw, local, anchor, scale*complex_iq(coarse),
                                                            scale*old_innovation, severity)
        clean = self.correct(features,anchor,factor,limit)
        adjusted = CorrectedAction(action, self.action_shrinkage*coefficients)
        new_innovation = adjusted.adjoint(observed-adjusted(normalized))
        old = reused_map(action, normalized, normalized, sigma[:, None], old_innovation)
        new = reused_map(adjusted, normalized, normalized, sigma[:, None], new_innovation)
        delta = new-old
        if self.priors is None:
            delta = radial_component(normalized, delta)
        cap = EDIT_LIMIT * normalized.norm(dim=-1,keepdim=True)
        delta = delta * (cap/delta.norm(dim=-1,keepdim=True).clamp_min(1e-12)).clamp_max(1.)
        practical = anchor + scale*delta
        output = torch.where((severity > self.clean_limit)[:,None],practical,clean)
        dose = (output-anchor).norm(dim=-1,keepdim=True) / anchor.norm(dim=-1,keepdim=True).clamp_min(1e-12)
        return output, local, anchor, dose
