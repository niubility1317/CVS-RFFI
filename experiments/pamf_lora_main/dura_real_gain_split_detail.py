"""Train separate low-disturbance and Practical details on the same native representation."""

import torch

from experiments.pamf_lora_main.dura_real_gain_lifted_detail import (
    CLEAN_SCALE, CLOSURE_WEIGHT, MAX_EDIT, DetailNet, LiftedRecovery, risk_detail,
)
from experiments.pamf_lora_main.dura_real_gain_unified_spectral_precision import rms


CLEAN_LIMIT = CLEAN_SCALE * MAX_EDIT
PRACTICAL_LIMIT = 2 * CLEAN_LIMIT


def apply_head(head, features, anchor, factor, limit):
    edit = factor * head(features, anchor / factor)
    bound = limit * anchor.norm(dim=-1, keepdim=True)
    edit = edit * (bound / edit.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp_max(1.)
    return anchor + edit


class SplitDetailRecovery(LiftedRecovery):
    def __init__(self, original, anchor):
        super().__init__(original, anchor)
        self.practical = DetailNet()

    def correct(self, features, anchor, factor, limit):
        clean_output = apply_head(self.detail, features, anchor, factor, CLEAN_LIMIT)
        practical_output = apply_head(self.practical, features, anchor, factor, PRACTICAL_LIMIT)
        # The cue envelope stays at its clean floor until source-calibrated evidence of disturbance.
        disturbed = limit > CLEAN_LIMIT + 1e-7
        return torch.where(disturbed, practical_output, clean_output)


def clean_loss(output, source, anchor):
    size = rms(source).square().squeeze(-1)
    point = (output - source).abs().square().mean(1) / size
    edit = (output - anchor).abs().square().mean(1) / size
    return (point + CLOSURE_WEIGHT * risk_detail(output, source) + .5 * edit).mean()


def practical_loss(output, source, anchor):
    n = len(source)
    target = source.expand_as(output)
    size = rms(source).square().squeeze(-1)
    point = (output - target).abs().square().mean(-1) / size
    phase = risk_detail(output.flatten(0, 1), target.flatten(0, 1)).unflatten(0, (2, n))
    with torch.no_grad():
        reference = risk_detail(anchor.flatten(0, 1), target.flatten(0, 1)).unflatten(0, (2, n))
    core = point + CLOSURE_WEIGHT * phase + .75 * (phase - reference).clamp_min(0.)
    # Focus on the worse recovered view while preserving the paired source packet.
    consistency = (output[0] - output[1]).abs().square().mean(1) / size
    edit = (output - anchor).abs().square().mean(-1) / size
    return .5 * (core.mean() + core.amax(0).mean()) + .25 * consistency.mean() + .5 * edit.mean()
