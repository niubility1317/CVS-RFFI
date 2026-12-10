"""Separate whole-sample capture position from physics-constrained writeback."""

import torch
from torch.nn import functional as F

from .factorized_iq_restore import iq, power, real_dot
from .source_pair_consistency_model import (
    ConsistentRestorer, Result, coherence, no_wrap_advance, one_loss, soft_clip,
)
from .supported_iq_model import SupportedRestorer, TAIL, frame_masks


ARMS = ("aperture_discrete", "aperture_projected")


class HardCapture(SupportedRestorer):
    def capture_coordinate(self, probability):
        chosen = (probability > .5).to(probability.dtype)
        return chosen + (probability - probability.detach())


def supported_step(action, start, step, observation, measured, support):
    direction = support * step
    projected = measured * action.apply(direction)
    error = measured * (observation - action.apply(start))
    alpha = (real_dot(error, projected) / power(projected).clamp_min(1e-8)).clamp(0., 1.)
    return start + alpha * direction


class ApertureRestorer(ConsistentRestorer):
    def __init__(self, arm, delay):
        if arm not in ARMS:
            raise ValueError("Unknown hard capture architecture")
        super().__init__("conservative_inverse", delay, measurement=HardCapture("counterfactual_route", delay))
        self.aperture_arm = arm

    def forward(self, y, *, details=False):
        r = self.restorer(y, details=True)
        observed = y / r.scale
        z = r.measurement
        p = r.delayed.sigmoid()
        coordinate = self.restorer.capture_coordinate(p) * (self.delay / 24.)
        measured, support = frame_masks(z, coordinate)
        tail = F.pad(r.tail * (-r.log_spread).sigmoid(), (z.shape[-1] - TAIL, 0))
        tail = (1. - support) * tail
        anchor = (1. - coordinate) * z + coordinate * no_wrap_advance(z, self.delay) + tail

        x1, x2 = r.states
        receiver1, receiver2 = r.action.apply(x1), r.action.apply(x2)
        n = observed - z
        error = z - receiver2
        d = x2 - anchor
        level = power(n).clamp_min(1e-8).sqrt()
        features = torch.cat((iq(observed), iq(z), iq(receiver2), iq(error), iq(n),
                              r.activity[..., None].expand(-1, 1, y.shape[-1]),
                              support[:, None], iq(r.final)[:, :1]), dim=1)
        gate = self.gate(features).sigmoid()
        evidence = torch.cat((power(n), power(error), power(observed - receiver2), power(d),
                              power(observed - receiver1), power(x2 - r.coarse), coherence(n, error),
                              coherence(n, observed - receiver2), coherence(z, receiver2),
                              r.activity, p, r.log_spread), -1)
        trust = self.coherence(evidence).sigmoid()

        axis = z / z.abs().clamp_min(.08)
        measured1 = receiver1 - z
        measured2 = receiver2 - receiver1
        update1 = (measured1 * axis.conj()).real * axis
        update2 = (measured2 * axis.conj()).real * axis
        source1 = trust * gate[:, 0] * soft_clip(x1 - anchor, .14 + .50 * level)
        native1 = trust * gate[:, 0] * soft_clip(update1 + .15 * (measured1 - update1), .18 * level + .006)
        if self.aperture_arm == "aperture_projected":
            first = supported_step(r.action, anchor, source1, z, measured, support)
        else:
            first = anchor + support * source1
        source2 = trust * gate[:, 1] * soft_clip(x2 - first, .14 + .50 * level)
        native2 = trust * gate[:, 1] * soft_clip(update2 + .15 * (measured2 - update2), .18 * level + .006)
        if self.aperture_arm == "aperture_projected":
            final = supported_step(r.action, first, source2, z, measured, support)
            # Reduce the native follow-up when the two forward reads disagree.
            agreement = (.50 + .50 * coherence(receiver1 - z, receiver2 - z)).clamp(0., 1.)
            native2 = agreement * native2
        else:
            final = first + support * source2
        first = (1. - coordinate) * (z + native1) + coordinate * first
        final = (1. - coordinate) * (z + native1 + native2) + coordinate * final
        result = Result(final, z, anchor, first, gate, r, coordinate, tail)
        return result if details else final * r.scale


def aperture_loss(model, state, observed, clean, reference, signal, active, probe_data, ends, *, delay_target=None):
    loss = one_loss(model, state, observed, clean, reference, signal, active, probe_data, ends,
                    delay_target=delay_target)
    if model.aperture_arm == "aperture_discrete":
        return loss
    target = (clean if model.delay else signal) / state.raw.scale
    support = state.raw.window
    for before, after in ((state.anchor, state.candidate), (state.candidate, state.final)):
        edit = support * (after - before)
        residual = support * (target - before)
        regret = F.relu(power(edit) - 2 * real_dot(edit, residual)) / (.06 + power(residual))
        loss = loss + .3 * regret.mean()
    return loss


def training_loss(model, first, _second, clean, reference, signal, active, probe, forward, adjoint, ends, *, delay_target=None):
    state = model(first, details=True)
    return aperture_loss(model, state, first, clean, reference, signal, active,
                         (probe, forward, adjoint), ends, delay_target=delay_target)
