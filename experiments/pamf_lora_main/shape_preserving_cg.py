"""Separate packet amplitude from shape, with matched coarse and CG directions."""

from typing import NamedTuple

import torch
from torch.nn import functional as F

from .clean_effect_iq_model import (ARMS as CLEAN_ARMS, MAX_GAIN, CleanEffectRestorer,
                                   clean_effect_loss, project_gain)
from .factorized_iq_restore import ConvStack, iq, power, real_dot
from .overlap_innovation_iq_model import Frames
from .replay_guided_solver import replay_loss
from .structure_projected_iq_model import Writeback
from .trace_dose_iq_model import expand_window, window_mean


ARMS = ("phase_scaled_gain", "shape_local_gain", "shape_coarse_cg")
REFERENCE_LENGTH = 256


def scaled_phase_rate(rate, length):
    # Physical phase increments retain their original values and supervision.
    return rate.detach() + (REFERENCE_LENGTH / length) ** .5 * (rate - rate.detach())


def orthogonal_edit(edit, center, support):
    axis = center * support
    supported = edit * support
    coefficient = real_dot(axis, supported) / power(axis).clamp_min(1e-10)
    return supported - coefficient * axis


def rms(x):
    return power(x).clamp_min(1e-12).sqrt()


def reference_direction(delta, reference_rms):
    return delta * reference_rms / rms(delta)


class PhaseScaledGain(CleanEffectRestorer):
    def __init__(self):
        super().__init__(CLEAN_ARMS[0])

    def receiver_rotation(self, rate, length):
        return super().receiver_rotation(scaled_phase_rate(rate, length), length)


class ShapeWriteback(NamedTuple):
    base: Writeback
    estimates: torch.Tensor
    directions: tuple
    alternatives: tuple
    delay: torch.Tensor


class ShapeRestorer(PhaseScaledGain):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS[1:]:
            raise ValueError("Unknown shape recovery variant")
        self.residual_pair = arm == ARMS[2]
        self.gain_head = ConvStack(8, 2 if self.residual_pair else 1, (1, 4, 16, 48))

    def readout(self, action, measurement, anchor, filled, inverse, delay, support, bound):
        closure = measurement - action.apply(inverse)
        _, _, base = self.writeback(measurement, closure, filled, inverse, delay, support, bound)
        c = base.center
        coarse = anchor - c
        cg = inverse - c
        features = torch.cat((iq(c), iq(closure), iq(coarse), iq(cg)), 1)
        short = window_mean(self.gain_head(features))
        wide = short.unflatten(-1, (-1, 4)).mean(-1).repeat_interleave(4, -1)
        estimates = MAX_GAIN * short.lerp(wide, base.long_window[:, None]).tanh()
        level = rms(c * support)
        if self.residual_pair:
            directions = tuple(reference_direction(orthogonal_edit(v, c, support), level) for v in (coarse, cg))
            coefficients = estimates.mean(-1)
            score = coefficients.detach().abs() / .008
            weights = score.softmax(1)
            edits = tuple(direction * coefficients[:, i:i + 1] for i, direction in enumerate(directions))
            edit = edits[0] * weights[:, :1] + edits[1] * weights[:, 1:]
            # Compare with either signed direction at the actual edit's total RMS.
            common = ((power(directions[0]) > 1e-10) & (power(directions[1]) > 1e-10)
                      & (coefficients != 0).all(1, keepdim=True))
            energy = torch.where(common, power(edit), 0.).sqrt()
            alternatives = tuple(c + energy * estimates[:, i].mean(-1, keepdim=True).sign() * direction / rms(direction)
                                 for i, direction in enumerate(directions))
        else:
            directions = (c,)
            native = orthogonal_edit(c * expand_window(estimates[:, 0]), c, support)
            prior = support * base.proposal * expand_window(base.dose)
            edit = (1. - delay) * native + delay * prior
            alternatives = tuple(c + delay * prior + (1. - delay) * dose * level * native
                                 / rms(native) for dose in (.003, .012))
        final = c + edit
        base = base._replace(proposal=edit, radial=edit, dose=torch.ones_like(base.dose))
        return final, c + edit, ShapeWriteback(base, estimates, directions, alternatives, delay)


def shape_loss(model, state, observed, clean, reference, signal, active, probes, ends, *,
               delay_target, phase_rate, exact_push, exact_leverage):
    if not isinstance(model, ShapeRestorer):
        return clean_effect_loss(model, state, observed, clean, reference, signal, active, probes, ends,
                                 delay_target=delay_target, phase_rate=phase_rate, exact_push=exact_push,
                                 exact_leverage=exact_leverage)
    write = state.raw.write
    raw = type(state.raw)(**vars(state.raw))
    raw.write = write.base
    inherited = state._replace(raw=raw)
    s, ref = (value / state.raw.scale for value in (signal, reference))
    native = ~delay_target[:, None]
    with torch.no_grad():
        # Clean targets are defined in the receive gain gauge. The model still
        # sees the unmodified native packet, and the front still learns true noise removal.
        all_samples = torch.ones_like(s.real)
        if model.residual_pair:
            reach = orthogonal_edit(ref - s, s, all_samples)
        else:
            ratio, _ = project_gain(s, ref - s)
            reach = orthogonal_edit(s * expand_window(ratio.clamp(-MAX_GAIN, MAX_GAIN)), s, all_samples)
        target = torch.where(native, s + reach, ref)
        center = write.base.center.detach()
        normalized_error = orthogonal_edit(ref - center, center, state.mask.detach())
        if model.residual_pair:
            opt = torch.cat(tuple(real_dot(d, normalized_error) / (.02 + power(d))
                                  for d in (v.detach() for v in write.directions)), 1)
        else:
            opt, _ = project_gain(center, normalized_error)
            # The taught window gains must not spend capacity on uniform scaling.
            energy = window_mean(center.abs().square())
            opt = opt - (energy * opt).sum(-1, keepdim=True) / energy.sum(-1, keepdim=True).clamp_min(1e-7)
        opt = opt.clamp(-MAX_GAIN, MAX_GAIN)

    baseline = replay_loss(model, inherited, observed, clean, reference, signal, active, probes, ends,
                           delay_target=delay_target, phase_rate=phase_rate, exact_push=exact_push,
                           exact_leverage=exact_leverage, output_target=target)
    estimates = write.estimates.mean(-1) if model.residual_pair else write.estimates[:, 0]
    valid = active[:, None] if model.residual_pair else (active[:, None] & native)
    dose = F.smooth_l1_loss(estimates / MAX_GAIN, opt / MAX_GAIN, beta=.12, reduction="none")
    identity = (~active[:, None]) * (estimates / MAX_GAIN).square()
    frames = Frames(s)
    spec = frames.analysis(s)
    spectral = (frames.analysis(state.measured) - spec).abs().square() / (.08 + spec.abs().square())
    return baseline + .24 * (valid * dose).mean() + .08 * identity.mean() + .22 * spectral.mean()


def training_loss(model, y, _second, clean, reference, signal, active, p, ap, ah, ends, **labels):
    return shape_loss(model, model(y, details=True), y, clean, reference, signal, active,
                      (p, ap, ah), ends, **labels)
