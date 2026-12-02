"""Adjust the R07 operator and the incremental priors in the same native solve."""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main.dura_real_gain_observation_increment import ObservationIncrement
from experiments.pamf_lora_main.dura_real_gain_unified_spectral_precision import rms
from experiments.pamf_restoration.models import pair, zero_output
from experiments.pamf_uncertainty_restore.models import weighted_map


TAP_UPDATES = 8
ACTION_EDIT_LIMIT = .15


class ActionCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv1d(10, 24, 5, padding=2), nn.SiLU(),
                                      nn.Conv1d(24, 24, 3, padding=2, dilation=2), nn.SiLU())
        self.point = zero_output(nn.Conv1d(24, 4, 1))
        self.whole = zero_output(nn.Linear(49, 2 * TAP_UPDATES + 1))

    def forward(self, context, original):
        observed, coarse = context.observed, context.coarse
        scale = rms(observed)
        error = observed - original(coarse)
        inputs = torch.cat([pair(x / scale) for x in (observed, coarse, error)]
                           + [pair(original.main - 1.), pair(original.image)], dim=1)
        encoded = self.features(inputs)
        point = self.point(encoded).tanh()
        log_variance = context.variance.log().clamp(-20., 4.)[:, None] / 8.
        global_features = torch.cat((encoded.mean(-1), encoded.abs().mean(-1), log_variance), dim=1)
        whole = self.whole(global_features).tanh()
        taps = .12 * torch.complex(whole[:, :TAP_UPDATES], whole[:, TAP_UPDATES:2 * TAP_UPDATES])
        kernel = original.kernel + F.pad(taps, (0, original.kernel.shape[-1] - TAP_UPDATES))
        kernel = kernel * (original.kernel.norm(dim=-1, keepdim=True)
                           / kernel.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        main = original.main * torch.polar(1. + .15 * point[:, 0], .15 * point[:, 1])
        image = original.image + .08 * torch.complex(point[:, 2], point[:, 3])
        variance = context.variance * (1.5 * whole[:, -1]).exp()
        return Action(kernel, main, image), variance


class ActionRefinedIncrement(ObservationIncrement):
    def __init__(self, source):
        super().__init__(source)
        self.action_correction = ActionCorrection()

    def refine(self, context, original):
        action, variance = self.action_correction(context, original)
        solution = weighted_map(action, context.observed, context.coarse, variance, steps=2, initial=context.coarse)
        edit = context.scale * (solution - context.solution)
        allowance = ACTION_EDIT_LIMIT * rms(context.anchor)
        improved_anchor = context.anchor + edit * (allowance / rms(edit)).clamp_max(1.)
        adapted = context._replace(variance=variance, solution=solution, anchor=improved_anchor)
        early, final, _ = super().refine(adapted, action)
        return early, final, context.anchor


def paired_observation_loss(model, context, clean):
    original = Action(context.kernel, context.main, context.image)
    action, variance = model.action_correction(context, original)
    repeated = clean.repeat(len(context.observed) // len(clean), 1) / context.scale
    residual = (action(repeated) - context.observed).abs().square().mean(-1)
    power = rms(context.observed).flatten().square()
    fidelity = ((residual / power).clamp_min(1e-6)).sqrt().mean()
    empirical = (.5 * residual.detach()).clamp(1e-8, 1.)
    calibration = F.smooth_l1_loss(variance.log(), empirical.log())
    return .10 * fidelity + .01 * calibration
