"""Use a real spectral gain inside a noise-aware physical receive solve."""

from typing import NamedTuple

import torch
from torch.nn import functional as F

from .bounded_shape_recovery import BoundedRestorer, recovery_loss
from .factorized_iq_restore import ConvStack, as_complex, iq, power
from .overlap_innovation_iq_model import Frames
from .replay_guided_solver import two_updates
from .trace_dose_iq_model import expand_window, window_mean


ARMS = ("matched_fixed_precision", "spectral_rhs_weight", "spectral_normal_weight")


def equal_average_multiplier(logits, precision):
    """Move weight between bands while fixing the total precision of each frame."""
    estimate = logits.tanh()
    center = (precision * estimate).sum(-1, keepdim=True) / precision.sum(-1, keepdim=True).clamp_min(1e-9)
    return 1. + .175 * (estimate - center)


class SpectrumState(NamedTuple):
    first: torch.Tensor
    log_leverage: torch.Tensor
    prefix_weight: torch.Tensor
    projected: tuple
    multipliers: tuple
    observation_weights: torch.Tensor
    capture_confidence: torch.Tensor


class SpectralPrecisionRestorer(BoundedRestorer):
    def __init__(self, arm):
        super().__init__("bounded_cg")
        if arm not in ARMS[1:]:
            raise ValueError("Unknown spectral precision architecture")
        self.weight_both = arm == ARMS[2]
        self.spectral_weight = ConvStack(6, 1, (1, 3, 9, 21), spectral=True)
        torch.nn.init.zeros_(self.spectral_weight.output.weight)
        torch.nn.init.zeros_(self.spectral_weight.output.bias)

    def invert(self, frames, action, measurement, anchor, ridge, precision, capture, support):
        initial_projection = action.apply(anchor)
        error = measurement - initial_projection
        feature = torch.cat((iq(measurement), iq(anchor), iq(initial_projection), iq(error),
                             iq(action.adjoint(error))), 1)
        leverage, prefix = window_mean(self.geometry(feature)).unbind(1)
        leverage = 4. * leverage.tanh()
        prefix = prefix[:, :1].sigmoid()
        confidence = capture + (1 - capture) * prefix
        observed = frames.analysis(confidence * measurement)

        def weighting(z, multiplier=1.):
            return confidence * frames.adjoint(precision * multiplier * frames.analysis(confidence * z))

        previous = anchor
        stages, projections, multipliers = [], [], []
        for prior_net in self.priors:
            update = action.adjoint(weighting(measurement - action.apply(previous)))
            scale = (.01 + power(update)).sqrt()
            context = torch.cat((iq(measurement), iq(anchor), iq(previous), iq(update / scale),
                                 iq(previous - anchor), expand_window(leverage)[:, None]), 1)
            prior = previous + .20 * support * as_complex(prior_net(context).tanh())
            projected = frames.analysis(confidence * action.apply(prior))
            residual = observed - projected
            y_energy = observed.abs().square()
            q_energy = projected.abs().square()
            ratio = observed.conj() * residual / (.025 + y_energy + q_energy)
            spec = torch.stack((y_energy.log1p(), q_energy.log1p(), residual.abs().square().log1p(),
                                ratio.real, ratio.imag, precision.log()), 2)
            logits = self.spectral_weight(spec.flatten(0, 1))[:, 0].unflatten(0, observed.shape[:2])
            change = equal_average_multiplier(logits, precision)

            def adapted(z):
                return weighting(z, change)

            left = adapted if self.weight_both else weighting
            previous = two_updates(action, left, measurement, prior, previous, ridge, support,
                                   rhs_weight=adapted)
            stages.append(previous)
            projections.append(projected)
            multipliers.append(change)
        return previous, SpectrumState(stages[0], leverage, prefix, tuple(projections), tuple(multipliers),
                                      precision, confidence)


def spectral_loss(model, state, observed, clean, reference, signal, active, probes, ends, **labels):
    base = recovery_loss(model, state, observed, clean, reference, signal, active, probes, ends, **labels)
    if not isinstance(model, SpectralPrecisionRestorer):
        return base
    known = signal / state.raw.scale
    stage = state.raw.solver
    frames = Frames(known)
    with torch.no_grad():
        c = stage.capture_confidence
        reference_spectrum = frames.analysis(c * known)
        remaining = frames.analysis(c * (state.measured - known)).abs().square()
        operator_error = (frames.analysis(c * state.raw.action.apply(reference / state.raw.scale))
                          - reference_spectrum).abs().square()
        targets = []
        for projected in stage.projected:
            useful = (reference_spectrum - projected).abs().square()
            trust = useful / (.003 + useful + remaining + operator_error)
            targets.append(equal_average_multiplier(2. * trust - 1., stage.observation_weights))
    penalty = sum(F.smooth_l1_loss(a, b, beta=.08, reduction="none").mean((1, 2))
                  for a, b in zip(stage.multipliers, targets, strict=True))
    return base + .10 * (active * penalty).mean()


def training_loss(model, y, _other, clean, reference, signal, active, p, ap, ah, ends, **labels):
    return spectral_loss(model, model(y, details=True), y, clean, reference, signal, active,
                         (p, ap, ah), ends, **labels)
