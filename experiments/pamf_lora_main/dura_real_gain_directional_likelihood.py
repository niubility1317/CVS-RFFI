"""Resolve temporal and phase-preserving spectral edits against observed IQ separately."""

import torch

from experiments.pamf_lora_main.dura_real_gain_observed_residual import (
    PROFILE_FIELDS as OBSERVATION_FIELDS,
    ObservedResidualRecovery,
)


PROFILE_FIELDS = (*OBSERVATION_FIELDS, 'temporal_likelihood_factor', 'spectral_likelihood_factor')


@torch.no_grad()
def direction_coefficients(residual, temporal, spectral, variance, receive_power):
    """Fit two real coefficients around unity in the current receive coordinates."""
    def inner(left, right):
        return (left.conj() * right).real.mean(-1, keepdim=True) / receive_power

    noise = (variance / receive_power).clamp_min(1.e-6)
    temporal_diag = 2. * inner(temporal, temporal) + noise
    spectral_diag = 2. * inner(spectral, spectral) + noise
    coupling = inner(temporal, spectral)
    determinant = (temporal_diag * spectral_diag - coupling.square()).clamp_min(1.e-12)

    # Fit changes about the unweighted proposals. The extra diagonal precision
    # penalizes departure from each unit coefficient in proportion to its power and noise.
    innovation = residual - temporal - spectral
    temporal_rhs = inner(temporal, innovation)
    spectral_rhs = inner(spectral, innovation)
    temporal_delta = (spectral_diag * temporal_rhs - coupling * spectral_rhs) / determinant
    spectral_delta = (temporal_diag * spectral_rhs - coupling * temporal_rhs) / determinant
    return (1. + torch.cat((temporal_delta, spectral_delta), dim=1)).clamp(.5, 1.5)


class DirectionalLikelihoodRecovery(ObservedResidualRecovery):
    """Apply receive-space coefficients before the existing normalized two-step correction."""

    @staticmethod
    @torch.no_grad()
    def weight_directions(action, residual, temporal, spectral, variance, power, anchor_rms):
        receive_power = (power * anchor_rms.square()).clamp_min(1.e-12)
        return direction_coefficients(residual, action(temporal), action(spectral), variance, receive_power)

    def refine(self, context, action, *, directional=True, **options):
        return super().refine(context, action, direction_rule=self.weight_directions if directional else None,
                              **options)
