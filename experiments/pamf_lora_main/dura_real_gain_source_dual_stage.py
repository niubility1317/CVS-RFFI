"""Two independently fitted DURA priors with real gain inside each MAP update."""

from math import log

import torch
from torch import nn

from experiments.pamf_lora_main.dura_real_gain_observation_increment import IncrementPrior, ObservationIncrement
from experiments.pamf_lora_main.dura_real_gain_unified_spectral_precision import rms
from experiments.pamf_r65_inference.program import reused_map


class SourceStagePrior(IncrementPrior):
    def __init__(self):
        super().__init__((12, 16, 28, 40))
        self.log_noise_scale = nn.Parameter(torch.zeros(()))

    def noise_variance(self, variance):
        return variance * torch.exp(log(4.) * self.log_noise_scale.tanh())


class SourceDualStage(ObservationIncrement):
    """Learn both coarse-centered priors while preserving the lawful anchor at initialization."""

    def __init__(self, source):
        super().__init__(source)
        self.priors = nn.ModuleList(SourceStagePrior() for _ in range(2))

    def refine(self, context, action, *, spectral=True, calibrate_variance=True, project_edit=None):
        observed, coarse, local, scale, variance = context[:5]
        anchor = context.anchor / scale
        state = anchor
        budget = .65 * rms(anchor)
        variance = variance.reshape(len(state), 1)
        stages = []
        for prior in self.priors:
            noise = prior.noise_variance(variance) if calibrate_variance else variance
            log_noise = (noise.log().clamp(-16, 4) / 8.).unsqueeze(-1).expand(-1, 1, state.shape[-1])
            residual = action.adjoint(observed - action(state))
            edit = prior(observed, coarse, state, local, residual, log_noise, spectral=spectral)
            neutral = reused_map(action, coarse, state, noise, residual)
            solved = reused_map(action, coarse + context.strength * edit, state, noise, residual)
            displacement = solved - neutral
            bounded = (displacement * (budget / rms(displacement)).clamp_max(1.) if project_edit is None
                       else project_edit(displacement, anchor))
            state = anchor + bounded
            stages.append(context.anchor + scale * bounded)
        return (*stages, context.anchor)


def difficult_pair_loss(logits, soft_clean, baseline):
    """Give persistent source-pair failures weight without using TX or group labels."""
    target = soft_clean.unsqueeze(0)
    errors = -(logits[-1, :2].log_softmax(-1) * target).sum(-1)
    before = -(baseline[:2].log_softmax(-1) * target).sum(-1)
    risk = errors.amax(0)
    weight = 1. + before.amax(0).detach().clamp(0., 2.)
    return .25 * (risk * weight).mean() / weight.mean()
