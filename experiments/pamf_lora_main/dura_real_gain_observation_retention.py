"""Protect the source identity margin of both restoration stages and raw IQ."""

import math

import torch
from torch import nn

from experiments.pamf_lora_main.dura_real_gain_observation_increment import ObservationIncrement
from experiments.pamf_lora_main.dura_real_gain_unified_spectral_precision import rms
from experiments.pamf_restoration.models import zero_output


class ProtectedObservationIncrement(ObservationIncrement):
    def __init__(self, source):
        super().__init__(source)
        self.raw_mix = nn.Sequential(nn.Linear(4, 12), nn.SiLU(), zero_output(nn.Linear(12, 1)))

    def refine(self, context, action):
        first, final, anchor = super().refine(context, action)
        observed, scale, variance, trust = context.observed, context.scale, context.variance, context.strength
        raw = scale * observed
        power = rms(raw)
        relative_edit = (rms(anchor - raw) / power).log1p()
        phase_agreement = (anchor.conj() * raw).real.mean(-1, keepdim=True) / (rms(anchor) * power)
        noise = (variance[:, None] / rms(observed).square()).log().clamp(-20., 4.) / 8.
        features = torch.cat((trust, relative_edit, phase_agreement, noise), dim=1)
        blend = .60 * (1. - trust).square() * self.raw_mix(features).clamp(0., 1.)
        return first + blend * (raw - first), final + blend * (raw - final), anchor


def log_odds(logits):
    n = logits.shape[-1]
    diagonal = torch.eye(n, dtype=torch.bool, device=logits.device)
    alternatives = logits.unsqueeze(-2).masked_fill(diagonal, float('-inf')).logsumexp(-1)
    return logits - alternatives


def class_retention(soft_target, student, reference):
    previous = log_odds(reference.detach())
    margin = log_odds(student)
    support = soft_target * previous.sigmoid().square()
    drop = (previous.clamp(-4., 3.) - margin).relu()
    risk = (support * drop).sum((0, 1)) / (support.sum((0, 1)) + .75)
    return (torch.logsumexp(1.25 * risk, dim=0) - math.log(len(risk))) / 1.25


def stage_retention(logits, soft_target, anchor):
    early = class_retention(soft_target, logits[0], anchor)
    final = class_retention(soft_target, logits[1], anchor)
    after_early = class_retention(soft_target, logits[1], logits[0])
    clean_ce = -(soft_target * logits[1, 2].log_softmax(-1)).sum(-1).mean()
    return .40 * early + .60 * final + .50 * after_early + .35 * clean_ce
