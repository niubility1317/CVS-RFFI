"""Use positive spectral corrections of the observation residual in both CG stages."""

import torch
from torch import nn

from experiments.pamf_lora_main.dura_real_gain_relative_map import (
    EDIT_LIMIT, PositiveSpectralEdit, RelativeMapRecovery, action_power, solve_edit,
)
from experiments.pamf_lora_main.dura_real_gain_unified_spectral_precision import rms


MAX_RESIDUAL_EDIT = .30
PROFILE_FIELDS = ('action_power', 'nominal_variance', 'relative_observation_residual',
                  'relative_observation_rhs', 'relative_solved_observation_edit', 'observation_edit_retention',
                  'relative_prior', 'protection_strength')


def normalized_evidence(gain, action, observed, modeled, residual, power, limit):
    """Move a phase-preserving residual edit back into the restored-IQ coordinates."""
    filtered = gain(observed, residual, modeled)
    rhs = action.adjoint(filtered) / power
    return rhs * (limit / rms(rhs)).clamp_max(1.)


class ObservedResidualRecovery(RelativeMapRecovery):
    """Keep the same native interface and strong anchor, with a data-term innovation."""

    def __init__(self, source, *, measurement_type=PositiveSpectralEdit):
        super().__init__(source)
        self.measurement_gain = nn.ModuleList(measurement_type() for _ in self.priors)

    def refine(self, context, action, *, real_gain=True, observation_term=True, profile=False,
               step_rule=None, direction_rule=None):
        observed, coarse, _, scale, variance = context[:5]
        anchor = context.solution
        current = anchor
        modeled = action(anchor)
        variance = variance[:, None]
        power = action_power(action, anchor, modeled)
        log_noise = ((variance / power).log().clamp(-18., 6.) / 8.).unsqueeze(-1).expand(-1, 1, anchor.shape[-1])
        anchor_rms = rms(anchor)
        limit = EDIT_LIMIT * anchor_rms
        evidence_limit = MAX_RESIDUAL_EDIT * anchor_rms
        outputs, diagnostics = [], []
        for index, (prior, gain) in enumerate(zip(self.priors, self.measurement_gain, strict=True)):
            residual = observed - modeled
            adjoint = action.adjoint(residual)
            temporal, spectral = prior(observed, coarse, current, adjoint, log_noise, real_gain=real_gain)
            proposal = temporal + spectral
            if observation_term:
                rhs = normalized_evidence(gain, action, observed, modeled, residual, power, evidence_limit)
            else:
                rhs = torch.zeros_like(proposal)
            factors = None
            if direction_rule is not None:
                factors = direction_rule(action, residual, temporal + rhs, spectral, variance, power, anchor_rms)
                temporal_weight, spectral_weight = factors.split(1, dim=1)
                proposal = temporal_weight * temporal + spectral_weight * spectral
                rhs = temporal_weight * rhs
            update = solve_edit(action, proposal + rhs, power)
            multiplier = (None if step_rule is None else
                          step_rule(gain, action, observed, residual, update, variance, power, anchor_rms))
            if profile:
                without = solve_edit(action, proposal, power)
                proposed = rhs.abs().square().mean(-1, keepdim=True).sqrt()
                transmitted = (update - without).abs().square().mean(-1, keepdim=True).sqrt()
                keep = torch.where(proposed > 1.e-6 * anchor_rms, transmitted / proposed.clamp_min(1.e-20), 0.)
                prior_ratio = proposal.abs().square().mean(-1, keepdim=True).sqrt() / anchor_rms
                row = (power, variance, rms(residual) / rms(observed), proposed / anchor_rms,
                       transmitted / anchor_rms, keep, prior_ratio, context.strength)
                if multiplier is not None:
                    row += (multiplier,)
                if factors is not None:
                    row += (factors,)
                diagnostics.append(torch.cat(row, dim=1))
            if multiplier is not None:
                update = update * multiplier
            displaced = (current - anchor) + context.strength * update
            limited = displaced * (limit / rms(displaced)).clamp_max(1.)
            current = anchor + limited
            outputs.append(context.anchor + scale * limited)
            if index == 0:
                modeled = action(current)
        parts = (outputs[0], outputs[1], context.anchor)
        return (parts, torch.stack(diagnostics, dim=1)) if profile else parts
