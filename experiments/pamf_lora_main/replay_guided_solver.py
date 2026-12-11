"""Train an IQ-only two-stage solve using exact same-packet simulator responses."""

from typing import NamedTuple

import torch

from .cross_window_iq_model import ARMS as PEER_ARMS, CrossWindowRestorer, peer_loss
from .factorized_iq_restore import ConvStack, as_complex, iq, power, real_dot
from .source_pair_consistency_model import no_wrap_advance, soft_clip
from .supported_iq_model import TAIL, frame_masks
from .trace_dose_iq_model import expand_window, window_mean


ARMS = ("replay_dual_stage", "replay_preconditioned")
REPLAY_SOURCE = "r60_exact_receiver_adjoint_and_normal_v1"


def advance(y, delay):
    return y + delay * (no_wrap_advance(y, TAIL) - y)


def two_updates(action, weight, measurement, prior, initial, ridge, support, normal_diagonal=None, rhs_weight=None):
    """Solve around the learned prior, warm-started by the preceding stage."""
    def apply_normal(v):
        return support * action.adjoint(weight(action.apply(support * v))) + ridge * v

    correction = support * (initial - prior)
    rhs_weight = weight if rhs_weight is None else rhs_weight
    rhs = support * action.adjoint(rhs_weight(measurement - action.apply(prior)))
    residual = rhs - apply_normal(correction)
    scaled = residual if normal_diagonal is None else residual / normal_diagonal
    direction = scaled
    dot = real_dot(residual, scaled)
    for _ in range(2):
        normal = apply_normal(direction)
        step = dot / real_dot(direction, normal).clamp_min(1e-10)
        correction = correction + step * direction
        residual = residual - step * normal
        scaled = residual if normal_diagonal is None else residual / normal_diagonal
        next_dot = real_dot(residual, scaled)
        direction = scaled + (next_dot / dot.clamp_min(1e-10)) * direction
        dot = next_dot
    return prior + support * correction


class Stages(NamedTuple):
    first: torch.Tensor
    log_leverage: torch.Tensor
    prefix_weight: torch.Tensor


class ReplayRestorer(CrossWindowRestorer):
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("Unknown replay-guided configuration")
        super().__init__(PEER_ARMS[1])
        self.precondition = arm == ARMS[1]
        self.geometry = ConvStack(10, 2, (1, 4, 16, 48))
        self.priors = torch.nn.ModuleList(ConvStack(11, 2, (1, 4, 16, 48)) for _ in range(2))

    def invert(self, frames, action, measurement, anchor, ridge, precision, capture, support):
        projected = action.apply(anchor)
        data_residual = measurement - projected
        physical = action.adjoint(data_residual)
        feature = torch.cat((iq(measurement), iq(anchor), iq(projected), iq(data_residual), iq(physical)), 1)
        log_leverage, prefix = window_mean(self.geometry(feature)).unbind(1)
        log_leverage = 4. * log_leverage.tanh()
        prefix_weight = prefix[:, :1].sigmoid()
        confidence = capture + (1 - capture) * prefix_weight
        diagonal = ridge + expand_window(log_leverage.exp()) if self.precondition else None

        def weight(z):
            return confidence * frames.adjoint(precision * frames.analysis(confidence * z))

        current = anchor
        outputs = []
        for prior in self.priors:
            residual = action.adjoint(weight(measurement - action.apply(current)))
            normalized = residual / (.01 + power(residual)).sqrt()
            context = torch.cat((iq(measurement), iq(anchor), iq(current), iq(normalized),
                                 iq(current - anchor), expand_window(log_leverage)[:, None]), 1)
            correction = .20 * support * as_complex(prior(context).tanh())
            current = two_updates(action, weight, measurement, current + correction, current,
                                  ridge, support, normal_diagonal=diagonal)
            outputs.append(current)
        return current, Stages(outputs[0], log_leverage, prefix_weight)

    def writeback(self, measurement, error, filled, inverse, delay, support, bound):
        _, _, state = super().writeback(measurement, error, filled, inverse, delay, support, bound)
        latent = soft_clip(support * (inverse - state.center), .22 + .7 * bound)
        proposal = state.proposal + delay * (latent - state.proposal)
        updated = state._replace(proposal=proposal)
        return state.center + proposal * expand_window(state.dose), state.center + proposal, updated


def replay_loss(model, state, observed, clean, reference, signal, active, probes, ends, *,
                delay_target, phase_rate, exact_push, exact_leverage, output_target=None):
    original = peer_loss(model, state, observed, clean, reference, signal, active, probes, ends,
                         delay_target=delay_target, phase_rate=phase_rate, output_target=output_target)
    level = state.raw.scale
    s, ref = signal / level, reference / level
    delay = delay_target[:, None].to(s.real.dtype)
    valid = active[:, None].to(s.real.dtype)
    teacher_anchor = advance(s, delay)
    action = state.raw.action
    predicted = action.adjoint(s - action.apply(teacher_anchor))
    push = exact_push / level
    push_loss = power(predicted - push) / (.025 + power(push))
    stages = state.raw.solver
    leverage = (stages.log_leverage - exact_leverage).square().mean(-1, keepdim=True)
    _, support = frame_masks(s, delay)
    stage_loss = power(support * (stages.first - ref)) / (.15 + power(ref))
    return original + (.55 * valid * push_loss + .12 * leverage + .22 * stage_loss).mean()


def training_loss(model, y, _other, clean, reference, signal, active, p, ap, ah, ends, **labels):
    return replay_loss(model, model(y, details=True), y, clean, reference, signal, active, (p, ap, ah),
                       ends, **labels)
