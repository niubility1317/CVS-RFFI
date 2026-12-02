"""Bounded residual time alignment of the native real-gain/DURA recovery."""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_lora_main.dura_real_gain_stage_trust import TrustedStageRecovery
from experiments.pamf_lora_main.dura_real_gain_stationary_prior import source_proposal_loss
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_restoration.models import zero_output


MAX_DELAY = .35
TIMING_WEIGHT = .20
CLEAN_WEIGHT = .25


def delay_basis(signal):
    before = F.pad(signal[..., :-1], (1, 0))
    after = F.pad(signal[..., 1:], (0, 1))
    return .5 * (before - after), before + after - 2. * signal


def delay_edit(delay, slope, curvature):
    t = delay[:, None]
    return t * slope + .5 * t.square() * curvature


def relative_alignment(left, right):
    norms = left.norm(dim=-1) * right.norm(dim=-1)
    return (left.conj() * right).real.sum(-1) / norms.clamp_min(1e-8)


class TimingRefinementRecovery(TrustedStageRecovery):
    def __init__(self, original, anchor):
        super().__init__(original, anchor)
        self.delay_head = nn.Sequential(nn.Linear(7, 24), nn.SiLU(), zero_output(nn.Linear(24, 1)))

    def solve_stage(self, action, observed, prior, variance, context, extra_prior, *, reuse):
        if not reuse:
            return super().solve_stage(action, observed, prior, variance, context, extra_prior, reuse=False)
        if variance.shape != (len(observed),) or extra_prior is not None:
            raise ValueError('Residual reuse requires one R07 variance per packet')
        innovation = action.adjoint(observed - action(context))
        return reused_map(action, prior, context, variance[:, None], innovation)

    def refine_output(self, output, local, scale, observed, action, sigma, trust, *, trace):
        native = output / scale
        slope, curvature = delay_basis(native)
        residual = observed - action(native)
        adjoint = action.adjoint(residual)
        alternate = local / scale - native
        strength = trust[:, 0, 0].clamp(0., 1.)
        power = native.abs().square().mean(-1).clamp_min(1e-8)
        features = torch.stack((
            relative_alignment(slope, adjoint), relative_alignment(slope, alternate),
            relative_alignment(slope, observed - native),
            (residual.abs().square().mean(-1) / (2. * sigma)).log1p(),
            (alternate.abs().square().mean(-1) / power).log1p(),
            (slope.abs().square().mean(-1) / power).log1p(), strength,
        ), dim=-1).clamp(-12., 12.)
        delay = MAX_DELAY * self.delay_head(features).squeeze(-1).tanh() * strength
        refined = output + scale * delay_edit(delay, slope, curvature)
        if not bool(torch.isfinite(refined).all() & torch.isfinite(sigma).all() & (sigma > 0.).all()):
            raise FloatingPointError('Nonfinite timing recovery or invalid packet variance')
        return refined, (delay, native, slope) if trace else None


def without_timing(model, observed):
    return model.recover(observed, enable_output_refinement=False)[0]


@torch.no_grad()
def source_delay_target(native, slope, clean, batch):
    numerator = (slope.conj() * (clean - native)).real.sum(-1)
    denominator = slope.abs().square().sum(-1).clamp_min(1e-8)
    delay = (numerator / denominator).clamp(-MAX_DELAY, MAX_DELAY)
    delay[2 * batch:] = 0.
    return delay


def training_endpoints(model, teacher, left, right, clean):
    batch = len(clean)
    restored, trace = model.recover(torch.cat((left, right, clean)), trace=True)
    proposals, scale, observed, action, sigma, _, _, extra_prior, timing = trace
    source_clean = clean.repeat(3, 1) / scale
    delay, native, slope = timing
    target = source_delay_target(native, slope, source_clean, batch)
    distance = F.smooth_l1_loss(delay / MAX_DELAY, target / MAX_DELAY, reduction='none').reshape(3, batch)
    left_cost, right_cost, clean_cost = distance
    practical = .25 * (left_cost + right_cost) + .5 * torch.maximum(left_cost, right_cost)
    loss = source_proposal_loss(proposals, source_clean, observed, action, sigma, batch, extra_prior=extra_prior)
    loss = loss + TIMING_WEIGHT * (practical.mean() + CLEAN_WEIGHT * clean_cost.mean())
    wave = restored[0]
    return wave.reshape(3, 1, batch, -1), teacher(wave).reshape(3, 1, batch, -1), loss
