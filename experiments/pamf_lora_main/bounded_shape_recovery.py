"""Fit signed shape corrections with geometry-specific packet energy budgets."""

from typing import NamedTuple

import torch
from torch.nn import functional as F

from .factorized_iq_restore import ConvStack, iq, power, real_dot
from .overlap_innovation_iq_model import Frames
from .replay_guided_solver import replay_loss
from .shape_preserving_cg import (PhaseScaledGain, orthogonal_edit,
                                  reference_direction, rms, shape_loss)
from .structure_projected_iq_model import Writeback
from .trace_dose_iq_model import expand_window, window_mean


ARMS = ("expanded_shape_local", "bounded_cg", "bounded_cg_bands")
NATIVE_CAP = .006
ADVANCED_CAP = .048


class BoundedWriteback(NamedTuple):
    base: Writeback
    directions: tuple
    estimate: torch.Tensor
    uncertainty: torch.Tensor
    applied: torch.Tensor
    cap: torch.Tensor
    alternatives: tuple


class BoundedRestorer(PhaseScaledGain):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS[1:]:
            raise ValueError("Unknown bounded recovery candidate")
        self.use_bands = arm == ARMS[2]
        count = 2 if self.use_bands else 1
        self.gain_head = ConvStack(8, 2 * count, (1, 4, 16, 48))
        if self.use_bands:
            self.band = ConvStack(6, 1, (1, 3, 9), spectral=True)

    def band_proposal(self, center, estimate, correction, support, width):
        frame = Frames(center, width)
        f = frame.analysis(center * support)
        d0 = frame.analysis(estimate * support)
        d1 = frame.analysis(correction * support)
        p = f.abs().square()
        energy = .04 + p + d0.abs().square() + d1.abs().square()
        c0, c1 = f.conj() * d0 / energy, f.conj() * d1 / energy
        features = torch.stack((p.log1p(), energy.log1p(), c0.real, c0.imag, c1.real, c1.imag), 2)
        gain = self.band(features.flatten(0, 1))[:, 0].unflatten(0, f.shape[:2]).tanh()
        return frame.adjoint(f * gain)

    def readout(self, action, measurement, anchor, filled, inverse, delay, support, bound):
        residual = measurement - action.apply(inverse)
        _, _, base = self.writeback(measurement, residual, filled, inverse, delay, support, bound)
        c = base.center
        coarse, cg = anchor - c, inverse - c
        level = rms(c * support)
        vectors = (cg,)
        if self.use_bands:
            local = self.band_proposal(c, coarse, cg, support, 32)
            wide = self.band_proposal(c, coarse, cg, support, 128)
            band = local + expand_window(base.long_window) * (wide - local)
            vectors = (cg, band)
        directions = tuple(reference_direction(orthogonal_edit(v, c, support), level) for v in vectors)
        evidence = torch.cat((iq(c), iq(residual), iq(coarse), iq(cg)), 1)
        center = window_mean(self.gain_head(evidence)).mean(-1)
        mean, spread = center.chunk(2, dim=1)
        cap = NATIVE_CAP + delay * (ADVANCED_CAP - NATIVE_CAP)
        estimate = cap * mean.tanh()
        uncertainty = .5 * cap * spread.sigmoid()
        applied = estimate.sign() * (estimate.abs() - uncertainty).clamp_min(0.)
        if self.use_bands:
            # A convex mix preserves the packet RMS budget even when the directions agree.
            weight = (applied.abs() / (.12 * cap)).softmax(-1)
            applied = applied * weight
        edit = sum(applied[:, i:i + 1] * direction for i, direction in enumerate(directions))
        base = base._replace(proposal=edit, radial=edit, dose=torch.ones_like(base.dose))
        if self.use_bands:
            common = ((power(directions[0]) > 1e-10) & (power(directions[1]) > 1e-10)
                      & (estimate != 0).all(1, keepdim=True))
            amplitude = torch.where(common, power(edit), 0.).sqrt()
            alternatives = tuple(c + amplitude * estimate[:, i:i + 1].sign() * v / rms(v)
                                 for i, v in enumerate(directions))
        else:
            alternatives = tuple(c + fraction * cap * estimate.sign() * directions[0] for fraction in (.25, 1.))
        return c + edit, c + edit, BoundedWriteback(base, directions, estimate, uncertainty, applied, cap, alternatives)


def recovery_loss(model, state, observed, clean, reference, signal, active, probes, ends, *,
                  delay_target, phase_rate, exact_push, exact_leverage):
    if not isinstance(model, BoundedRestorer):
        return shape_loss(model, state, observed, clean, reference, signal, active, probes, ends,
                          delay_target=delay_target, phase_rate=phase_rate, exact_push=exact_push,
                          exact_leverage=exact_leverage)
    write = state.raw.write
    raw = type(state.raw)(**vars(state.raw))
    raw.write = write.base
    inherited = state._replace(raw=raw)
    s, ref = (x / state.raw.scale for x in (signal, reference))
    with torch.no_grad():
        native = ~delay_target[:, None]
        canonical = orthogonal_edit(ref - s, s, torch.ones_like(s.real)) + s
        target = torch.where(native, canonical, ref)
        c = write.base.center.detach()
        valid = state.mask.detach()
        error = orthogonal_edit(ref - c, c, valid)
        delta = tuple(v.detach() for v in write.directions)
        numerator = torch.cat([real_dot(v, error) for v in delta], 1)
        energy = torch.cat([power(v) for v in delta], 1)
        cap = write.cap.detach()
        desired = (numerator / (.02 + energy)).clamp(-cap, cap)
        # Retain an uncertainty estimate for wrongly signed amplitudes.
        discrepancy = (desired - write.estimate.detach()).abs().clamp_max(.5 * cap)
    objective = replay_loss(model, inherited, observed, clean, reference, signal, active, probes, ends,
                            delay_target=delay_target, phase_rate=phase_rate, exact_push=exact_push,
                            exact_leverage=exact_leverage, output_target=target)
    budget = F.smooth_l1_loss(write.estimate / cap, desired / cap, beta=.12, reduction="none")
    error_q = (discrepancy - write.uncertainty) / cap
    confidence = torch.maximum(.60 * error_q, -.40 * error_q)
    valid = active[:, None] & (energy > .02)
    relative_edit = (state.final - write.base.center) / cap
    clean_guard = (~active[:, None]) * power(relative_edit)
    identity_dose = (~active[:, None]) * (write.estimate / cap).square()
    return (objective + .25 * (valid * (budget + .25 * confidence)).mean()
            + .10 * clean_guard.mean() + .04 * identity_dose.mean())


def training_loss(model, y, _second, clean, reference, signal, active, p, ap, ah, ends, **labels):
    return recovery_loss(model, model(y, details=True), y, clean, reference, signal, active,
                         (p, ap, ah), ends, **labels)
