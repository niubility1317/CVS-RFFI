"""Train the center and physical solve with sample-matched simulator labels."""

from typing import NamedTuple

import torch
from torch.nn import functional as F

from .clean_effect_iq_model import project_gain
from .factorized_iq_restore import ConvStack, iq, power
from .replay_guided_solver import advance, replay_loss
from .shape_preserving_cg import PhaseScaledGain
from .supported_iq_model import frame_masks
from .trace_dose_iq_model import expand_window, window_mean


ARMS = ("trace_gain_center", "trace_gain_cg", "trace_exact_curvature")
CURVATURE_SOURCE = "r60_supported_receiver_normal_response_v1"
GAIN_CAP = .35
CG_CAP = .12


class Readout(NamedTuple):
    base: tuple
    center: torch.Tensor
    aligned: torch.Tensor
    real_gain: torch.Tensor
    applied: torch.Tensor


class SimulatorSupervisedRestorer(PhaseScaledGain):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unknown simulator-supervised recovery")
        self.cg_edit = arm != ARMS[0]
        self.curvature = arm == ARMS[2]
        self.gain_head = ConvStack(8, 3 if self.cg_edit else 2, (1, 4, 16, 48))
        torch.nn.init.zeros_(self.gain_head.output.weight)
        torch.nn.init.zeros_(self.gain_head.output.bias)

    def readout(self, action, measurement, anchor, filled, inverse, delay, support, bound):
        error = measurement - action.apply(inverse)
        _, _, base = self.writeback(measurement, error, filled, inverse, delay, support, bound)
        y = base.center
        controls = window_mean(self.gain_head(torch.cat(
            (iq(y), iq(advance(error, delay)), iq(anchor - y), iq(inverse - y)), 1,
        )))
        phase_delta = torch.angle(action.main[:, 1:] * action.main[:, :-1].conj())
        phase = advance(F.pad(phase_delta.cumsum(-1), (1, 0)), delay)
        phase = phase - phase[:, :1]
        amount = controls[:, 0].mean(-1, keepdim=True).tanh()
        angle = -support * amount * phase
        aligned = y * torch.polar(torch.ones_like(angle), angle)
        gain = GAIN_CAP * controls[:, 1].tanh()
        center = aligned * (1. + support * expand_window(gain))
        if self.cg_edit:
            candidate = support * (inverse - center)
            parallel, energy = project_gain(center * support, candidate)
            # Remove the actual per-window amplitude direction before mixing CG and real gain.
            parallel = parallel * (.02 + energy) / energy.clamp_min(1e-7)
            shape = candidate - support * center * expand_window(parallel)
            size = window_mean(shape.abs().square()).clamp_min(1e-12).sqrt()
            budget = CG_CAP * window_mean(center.abs().square()).clamp_min(1e-12).sqrt()
            direction = shape * expand_window(budget / torch.maximum(budget, size))
            coefficient = controls[:, 2].tanh()
            applied = direction * expand_window(coefficient)
        else:
            applied = torch.zeros_like(center)
        final = center + applied
        base = base._replace(center=center, proposal=applied, radial=applied, dose=torch.ones_like(base.dose))
        return final, final, Readout(base, center, aligned, gain, applied)


def reference_gauge(reference, anchor, support):
    """Fix only the unobservable packet-wide complex scale when supervising shape."""
    dot = (reference.conj() * anchor * support).mean(-1, keepdim=True)
    phase = torch.where(dot.abs() > 1e-7, dot / dot.abs().clamp_min(1e-7), 1.)
    gain = (power(anchor * support) / power(reference * support).clamp_min(1e-8)).sqrt()
    return reference * phase * gain


def supervised_loss(model, state, observed, clean, reference, signal, active, probes, ends, *,
                    delay_target, phase_rate, exact_push, exact_leverage, exact_response=None):
    write = state.raw.write
    raw = type(state.raw)(**vars(state.raw))
    raw.write = write.base
    inherited = state._replace(raw=raw)
    s, ref = (x / raw.scale for x in (signal, reference))
    delay = delay_target[:, None].to(s.real.dtype)
    _, support = frame_masks(s, delay)
    matched_clock = (state.delay_logit.detach() >= 0) == delay_target[:, None]
    valid = active[:, None] & matched_clock
    with torch.no_grad():
        true_anchor = advance(s, delay)
        target = reference_gauge(ref, true_anchor, support)
        target = torch.where(active[:, None], target, ref)
        target = support * target + (1. - support) * ref
        local_gain, energy = project_gain(write.aligned.detach() * support,
                                          (target - write.aligned.detach()) * support)
        local_gain = local_gain.clamp(-GAIN_CAP, GAIN_CAP)
    loss = replay_loss(model, inherited, observed, clean, reference, signal, active, probes, ends,
                       delay_target=delay_target, phase_rate=phase_rate, exact_push=exact_push,
                       exact_leverage=exact_leverage, output_target=target)
    center = power(support * (write.center - target)) / (.10 + power(support * target))
    gain = F.smooth_l1_loss(write.real_gain / GAIN_CAP, local_gain / GAIN_CAP, beta=.10, reduction="none")
    loss = loss + .40 * (valid * center).mean() + .20 * (valid * gain * energy / (.10 + energy)).mean()
    if model.curvature:
        if exact_response is None:
            raise ValueError("Missing same-packet normal action supervision")
        q = support * exact_push / raw.scale
        expected = exact_response / raw.scale
        response = support * raw.action.adjoint(raw.action.apply(q))
        normal_cost = power(response - expected) / (.02 * power(q) + power(expected)).clamp_min(1e-6)
        loss = loss + .30 * (active[:, None] * normal_cost).mean()
    return loss


def training_loss(model, y, _second, clean, reference, signal, active, p, ap, ah, ends, **labels):
    return supervised_loss(model, model(y, details=True), y, clean, reference, signal, active,
                           (p, ap, ah), ends, **labels)
