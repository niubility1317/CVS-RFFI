"""Separate denoising supervision from supported distortion correction."""

from typing import NamedTuple

import torch
from torch.nn import functional as F

from .factorized_iq_restore import ConvStack, iq
from .overlap_innovation_iq_model import Frames
from .replay_guided_solver import ARMS as SOLVER_ARMS, ReplayRestorer, replay_loss
from .structure_projected_iq_model import Writeback
from .trace_dose_iq_model import expand_window, window_mean


ARMS = ("clean_projected_gain", "clean_marginal_ladder")
DOSES = (0., .003, -.003, .006, -.006, .012, -.012, .024, -.024, .048, -.048, .096, -.096)
MAX_GAIN = .096
MAX_UNCERTAINTY = .048


def project_gain(axis, residual):
    energy = window_mean(axis.abs().square())
    dot = window_mean((axis.conj() * residual).real)
    return dot / (.02 + energy), energy


def choose_gain(estimate, uncertainty):
    doses = estimate.new_tensor(DOSES)
    # Normalize the exact quadratic change in error by the local axis energy.
    scores = 2 * (estimate[..., None] * doses - uncertainty[..., None] * doses.abs()) - doses.square()
    hard = doses[scores.argmax(-1)]
    soft = (scores.div(.00016).softmax(-1) * doses).sum(-1)
    return hard + (soft - soft.detach())


class GainWriteback(NamedTuple):
    base: Writeback
    estimate: torch.Tensor
    uncertainty: torch.Tensor
    gain: torch.Tensor
    delay: torch.Tensor

    def fixed_output(self, final, magnitude):
        native_fixed = (1. - self.delay) * self.estimate.sign() * magnitude
        # Keep the direction and active window mask of the selected readout.
        adjustment = (native_fixed - (1. - self.delay) * self.gain) * (self.gain != 0)
        return final + self.base.center * expand_window(adjustment)


class CleanEffectRestorer(ReplayRestorer):
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("Unknown clean-effect model")
        super().__init__(SOLVER_ARMS[0])
        self.ladder = arm == ARMS[1]
        self.coherent_phase = False
        self.write = ConvStack(8, 3, (1, 4, 16, 48))
        self.gain_head = ConvStack(8, 2 if self.ladder else 1, (1, 4, 16, 48))

    def readout(self, action, measurement, anchor, filled, inverse, delay, support, bound):
        received = action.apply(inverse)
        closure = measurement - received
        _, _, base = self.writeback(measurement, closure, filled, inverse, delay, support, bound)
        delivered = received - action.apply(anchor)
        features = torch.cat((iq(measurement), iq(closure), iq(delivered), iq(inverse - filled)), 1)
        local = window_mean(self.gain_head(features))
        wide = local.unflatten(-1, (-1, 4)).mean(-1).repeat_interleave(4, -1)
        joined = local.lerp(wide, base.long_window[:, None])
        estimate = MAX_GAIN * joined[:, 0].tanh()
        uncertainty = MAX_UNCERTAINTY * joined[:, 1].sigmoid() if self.ladder else torch.zeros_like(estimate)
        gain = choose_gain(estimate, uncertainty) if self.ladder else estimate
        edit = base.center * expand_window(gain)
        proposal = edit + delay * (base.proposal - edit)
        dose = 1. + delay * (base.dose - 1.)
        base = base._replace(proposal=proposal, radial=proposal, dose=dose)
        return (base.center + proposal * expand_window(dose), base.center + proposal,
                GainWriteback(base, estimate, uncertainty, gain, delay))


def clean_effect_loss(model, state, observed, clean, reference, signal, active, probes, ends, *,
                      delay_target, phase_rate, exact_push, exact_leverage):
    write = state.raw.write
    # The historical losses consume the ordinary solver readout.
    # Preserve the complete state of the readout used by frozen prediction.
    raw = type(state.raw)(**vars(state.raw))
    raw.write = write.base
    inherited = state._replace(raw=raw)
    s, ref = (value / state.raw.scale for value in (signal, reference))
    native = ~delay_target[:, None]
    with torch.no_grad():
        # Target the component of true propagation distortion reachable by real gain.
        coefficient, _ = project_gain(s, ref - s)
        reachable = s + s * expand_window(coefficient.clamp(-MAX_GAIN, MAX_GAIN))
        target = torch.where(native, reachable, ref)
        optimum, energy = project_gain(write.base.center.detach(), ref - write.base.center.detach())
        gain_target = optimum.clamp(-MAX_GAIN, MAX_GAIN)
        reliability = energy / (.15 + energy)

    baseline = replay_loss(model, inherited, observed, clean, reference, signal, active, probes, ends,
                           delay_target=delay_target, phase_rate=phase_rate, exact_push=exact_push,
                           exact_leverage=exact_leverage, output_target=target)
    native_weight = (active[:, None] & native) * reliability
    coefficient_loss = F.smooth_l1_loss(write.estimate / MAX_GAIN, gain_target / MAX_GAIN,
                                         reduction="none", beta=.12)
    dose_loss = (write.gain - gain_target).square() / MAX_GAIN ** 2
    cost = coefficient_loss + .5 * dose_loss
    if model.ladder:
        discrepancy = (write.estimate.detach() - gain_target).abs().clamp_max(MAX_UNCERTAINTY)
        deviation = (discrepancy - write.uncertainty) / MAX_UNCERTAINTY
        cost = cost + .20 * torch.maximum(.65 * deviation, -.35 * deviation)
    identity = (~active[:, None]) * (write.gain / MAX_GAIN).square()

    # Preserve weak receive-spectrum components that can be suppressed by a
    # large broadband edit even when its aggregate error gets smaller.
    frames = Frames(s)
    spectrum = frames.analysis(s)
    error = frames.analysis(state.measured) - spectrum
    shape_loss = (error.abs().square() / (.08 + spectrum.abs().square())).mean()
    return baseline + .24 * (native_weight * cost).mean() + .08 * identity.mean() + .22 * shape_loss


def training_loss(model, y, _second, clean, reference, signal, active, p, ap, ah, ends, **labels):
    return clean_effect_loss(model, model(y, details=True), y, clean, reference, signal, active,
                             (p, ap, ah), ends, **labels)
