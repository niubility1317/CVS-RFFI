"""Trace spectral gain through an unchanged two-step DURA solve."""

from math import log

import torch

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main.dura_real_gain_joint_trajectory import prior_center
from experiments.pamf_lora_main.dura_real_gain_unified_spectral_precision import rms
from experiments.pamf_r65_inference.program import reused_map


METRICS = ('weights_mean', 'weights_below_005', 'weights_above_095', 'noise_variance',
           'prior_edit_relative', 'cg_edit_relative', 'observed_retention',
           'directional_map_retention', 'source_guard_strength')


def restore_missing_gain(proposal, mixed, solved_without_gain, solved):
    """Restore half the missing spectral amplitude change without rotating the result."""
    p, m, u, s = torch.fft.fft(torch.stack((proposal, mixed, solved_without_gain, solved), dim=1),
                               dim=-1, norm='ortho').unbind(1)
    floor = .05 * rms(s)
    power = [(wave.abs() + floor).log() for wave in (p, m, u, s)]
    missing = (power[1] - power[0]) - (power[3] - power[2])
    correction = (.5 * missing.clamp(-log(1.5), log(1.5))).exp()
    return torch.fft.ifft(correction * s, norm='ortho')


def measure(weights, variance, mixed, raw_proposal, solved, neutral, anchor, action, strength):
    prior_edit = mixed - raw_proposal
    cg_edit = solved - neutral
    power = prior_edit.abs().square().mean(-1, keepdim=True)
    observed = action(prior_edit).abs().square().mean(-1, keepdim=True)
    relative_prior = power.sqrt() / rms(anchor)
    relative_cg = cg_edit.abs().square().mean(-1, keepdim=True).sqrt() / rms(anchor)
    active = relative_prior > 1e-6
    direction = observed / power.clamp_min(1e-20)
    estimated_retention = variance / (variance + SCALE**2 * direction)
    return torch.cat((
        weights.mean(-1, keepdim=True),
        (weights < .05).float().mean(-1, keepdim=True),
        (weights > .95).float().mean(-1, keepdim=True),
        variance,
        relative_prior,
        relative_cg,
        torch.where(active, relative_cg / relative_prior.clamp_min(1e-20), 0.),
        torch.where(active, estimated_retention, 0.),
        strength,
    ), dim=1)


def trace(model, context, ref, *, diagnostic=True):
    scale, observed, received, coarse, action, variance = context
    log_variance = (variance.log().clamp(-16, 4) / 8.).unsqueeze(-1).expand(-1, 1, observed.shape[-1])
    anchor, local = ref.anchor / scale, ref.local / scale
    current = anchor
    statistics = []
    for index, prior in enumerate(model.priors):
        adjoint = action.adjoint(observed - action(current))
        proposal = prior_center(prior, received, coarse, current, adjoint, log_variance)
        mixed, weights = model.gain(observed, proposal, local)
        solved = reused_map(action, mixed, current, variance, adjoint)
        if diagnostic or index == len(model.priors) - 1:
            without = reused_map(action, proposal, current, variance, adjoint)
        if diagnostic:
            statistics.append(measure(weights, variance, mixed, proposal, solved, without, anchor, action, ref.strength))
        replay = ref.anchor + ref.strength * (scale * solved - ref.anchor)
        current = replay / scale
    post_map = restore_missing_gain(proposal, mixed, without, solved)
    post_map = ref.anchor + ref.strength * (scale * post_map - ref.anchor)
    if not diagnostic:
        return post_map
    disabled = model.stages(context, ref, use_gain=False)[1]
    return (post_map, replay, disabled), torch.stack(statistics, dim=1)
