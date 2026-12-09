"""Refine a frozen nominal LoRa correction using the remaining received IQ."""

from typing import NamedTuple

import torch
from torch import nn

from .w24_observation_residual import CHIRP_POINTS
from .w24_r31_fixed_dose import BiasSplitTransfer, EPS, dose_seed, redirect_edit, unit_or
from .w24_r31_native_unroll import JointTemporalPrior


DOSE_REFINEMENT_ARM = 'native_dose_refinement'
DOSE_REFINEMENT_PARENT = 'native_spectral_bias_redraw'
DOSE_REFINEMENT_OBJECTIVE = 'r174_nominal_then_dose_refinement_v1'
DOSE_REFINEMENT_MULTIPLIER = 2.
DOSE_REFINEMENT_MODES = ('nominal', 'rescaled', 'refined', 'selected')
DOSE_REFINEMENT_METRICS = ('nominal_w24_mse', 'rescaled_w24_mse', 'refined_w24_mse',
                          'expanded_alignment', 'expanded_dose_error', 'select_refined', 'oracle_select_refined')


class DoseRefinementReadout(NamedTuple):
    nominal: torch.Tensor
    rescaled: torch.Tensor
    refined: torch.Tensor
    selected: torch.Tensor
    origin: torch.Tensor
    seed: torch.Tensor
    score: torch.Tensor


class DoseRefinementTransfer(nn.Module):
    def __init__(self):
        super().__init__()
        self.nominal = BiasSplitTransfer().eval().requires_grad_(False)
        channels = 20
        self.refine = JointTemporalPrior(channels=channels)
        nn.init.zeros_(self.refine.direct.weight)
        self.choose = nn.Sequential(nn.Linear(2 * channels, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.choose[-1].weight)
        nn.init.zeros_(self.choose[-1].bias)

    def details(self, observed, anchor, base, old, radius, active):
        with torch.no_grad():
            packets = self.nominal.direction_features(observed, anchor, base, old, radius, active)
            features, _, carrier, sigma, direction, origin, previous = packets
            initial, _, _, _ = self.nominal.proposals_from_features(packets)
            nominal = redirect_edit(initial, origin, previous, base, old, radius, active)
            delta = nominal - origin
            original_dose = direction.norm(dim=-1, keepdim=True)
            center = old + origin
            seed, feasible_dose = dose_seed(origin, center, radius, original_dose, DOSE_REFINEMENT_MULTIPLIER,
                                            unit_or(direction, torch.zeros_like(direction)))
            rescaled = redirect_edit(delta, origin, seed, base, old, radius, active)
            innovation = observed - (base + nominal)
            aligned_delta, aligned_innovation = (
                wave.unflatten(-1, (-1, CHIRP_POINTS)) * carrier.conj() / sigma for wave in (delta, innovation))
            new_fields = torch.stack((aligned_delta.real, aligned_delta.imag, aligned_innovation.real,
                                      aligned_innovation.imag), dim=2).asinh()
            scale = original_dose.clamp_min(EPS)
            growth = (feasible_dose / scale - 1.).clamp(0., 1.)
            spare = ((radius[:, None] - center.norm(dim=-1, keepdim=True)) / scale).clamp(0., 2.)
            cues = torch.cat((growth, spare), dim=1).to(features.dtype)[:, None, :, None]
            cues = cues.expand(-1, features.shape[1], -1, features.shape[-1])
            fields = torch.cat((features, new_fields, cues), dim=2)

        proposal = delta + self.nominal.native_estimate(self.refine(fields), aligned_delta, carrier, sigma)
        refined = redirect_edit(proposal, origin, seed, base, old, radius, active)
        pooled = torch.cat((fields.mean(dim=(1, 3)), fields.square().mean(dim=(1, 3)).clamp_min(1e-8).sqrt()), dim=1)
        score = self.choose(pooled).squeeze(1)
        selected = torch.where(((score > 0.) & active)[:, None], refined, nominal)
        return DoseRefinementReadout(nominal, rescaled, refined, selected, origin, seed, score)

    def forward(self, observed, anchor, base, old, radius, active):
        return self.details(observed, anchor, base, old, radius, active).selected


def refined_teacher(output, inputs, teacher):
    _, _, base, old, radius, active = inputs
    return redirect_edit(teacher - output.origin, output.origin, output.seed, base, old, radius, active)
