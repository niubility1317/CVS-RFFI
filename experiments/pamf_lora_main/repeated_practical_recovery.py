"""Recover one native IQ observation using training pairs with independent actions."""

from typing import NamedTuple

import torch

from .factorized_iq_restore import power
from .simulator_supervised_iq import ARMS as BASE_ARMS, SimulatorSupervisedRestorer, supervised_loss
from .supported_iq_model import frame_masks
from .trace_dose_iq_model import expand_window


ARMS = ("independent_practical_views", "independent_practical_consistency")
PROVENANCE = "r60_independent_practical_same_packet_v1"


class RepeatedPracticalRestorer(SimulatorSupervisedRestorer):
    def __init__(self, arm):
        super().__init__(BASE_ARMS[1])
        if arm not in ARMS:
            raise ValueError("Unknown independent practical training route")
        self.match_actions = arm == ARMS[1]


class Alternate(NamedTuple):
    observed: torch.Tensor
    reference: torch.Tensor
    signal: torch.Tensor
    labels: dict


def normalized_in_clean_frame(estimate, clean, support):
    level = power(clean * support).clamp_min(1e-8).sqrt()
    aligned = (estimate.conj() * clean * support).sum(-1, keepdim=True)
    phase = torch.where(aligned.abs() > 1e-7, aligned / aligned.abs().clamp_min(1e-7), 1.)
    amplitude = (level / power(estimate * support).clamp_min(1e-8).sqrt()).clamp(.25, 4.)
    return estimate * (phase * amplitude).detach() / level, clean / level


def agreement(first, second, clean, active, first_labels, second_labels):
    delay = first_labels["delay_target"][:, None].to(clean.real.dtype)
    _, support = frame_masks(clean, delay)
    x0, ref = normalized_in_clean_frame(first.final * first.raw.scale, clean, support)
    x1, _ = normalized_in_clean_frame(second.final * second.raw.scale, clean, support)
    first_leverage = first_labels["exact_leverage"].sigmoid()
    second_leverage = second_labels["exact_leverage"].sigmoid()
    confidence = expand_window(torch.minimum(first_leverage, second_leverage))
    weight = confidence * support * active[:, None]
    error = power(weight.sqrt() * (x0 - x1))
    for lag in (1, 8):
        a = x0[:, lag:] * x0[:, :-lag].conj()
        b = x1[:, lag:] * x1[:, :-lag].conj()
        truth = ref[:, lag:] * ref[:, :-lag].conj()
        visibility = torch.minimum(weight[:, lag:], weight[:, :-lag])
        local = ((a - b).abs().square() + .25 * ((a - truth).abs().square() + (b - truth).abs().square()))
        error = error + .20 * (visibility * local / (.10 + truth.abs().square())).mean(-1, keepdim=True)
    return error.mean()


def training_loss(model, y, _same_action_other, clean, reference, signal, active, p, ap, ah, ends, *,
                  alternate, **labels):
    first = model(y, details=True)
    second = model(alternate.observed, details=True)
    original = supervised_loss(model, first, y, clean, reference, signal, active, (p, ap, ah), ends, **labels)
    # R105 arbitrary probe responses belong to the original action only.
    zeros = torch.zeros_like(p)
    repeated = supervised_loss(model, second, alternate.observed, clean, alternate.reference,
                               alternate.signal, active, (zeros, zeros, zeros), ends, **alternate.labels)
    loss = .5 * (original + repeated)
    if model.match_actions:
        loss = loss + .35 * agreement(first, second, clean, active, labels, alternate.labels)
    return loss
