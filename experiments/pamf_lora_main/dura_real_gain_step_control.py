"""Bounded control of the two native correction steps using receive-space evidence."""

import torch
from torch import nn

from experiments.pamf_lora_main.dura_real_gain_observed_residual import (
    PROFILE_FIELDS as OBSERVATION_FIELDS,
    ObservedResidualRecovery,
)
from experiments.pamf_lora_main.dura_real_gain_relative_map import PositiveSpectralEdit
from experiments.pamf_lora_main.dura_real_gain_unified_spectral_precision import rms
from experiments.pamf_restoration.models import zero_output


PROFILE_FIELDS = (*OBSERVATION_FIELDS, 'update_step')


@torch.no_grad()
def step_features(observed, residual, update, projected, variance, power, anchor_rms):
    """Represent the proposed update and its effect on the current packet measurement."""
    def ratio(numerator, denominator):
        change = numerator.clamp_min(1.e-8).log() - denominator.clamp_min(1.e-8).log()
        return change.clamp(-8., 8.) / 8.

    error, effect = rms(residual), rms(projected)
    agreement = (residual.conj() * projected).real.mean(-1, keepdim=True)
    agreement = (agreement / (error * effect).clamp_min(1.e-12)).clamp(-1., 1.)
    return torch.cat((ratio(error, rms(observed)), ratio(variance, power), ratio(rms(update), anchor_rms),
                      ratio(effect, error), agreement, ratio(rms(residual - projected), error)), dim=1)


class StepMeasurementEdit(PositiveSpectralEdit):
    """A spectral observation head and a zero-initialized, packetwise step predictor."""

    def __init__(self):
        super().__init__()
        self.step_head = nn.Sequential(nn.Linear(6, 16), nn.SiLU(), zero_output(nn.Linear(16, 1)))

    def multiplier(self, features):
        # A zero logit gives an exact unit step. The maximum step is below 1.5.
        return 3. / (2. + torch.exp(-4. * self.step_head(features).tanh()))


class StepControlledRecovery(ObservedResidualRecovery):
    def __init__(self, source):
        super().__init__(source, measurement_type=StepMeasurementEdit)

    @staticmethod
    def choose_step(head, action, observed, residual, update, variance, power, anchor_rms):
        with torch.no_grad():
            projected = action(update)
        return head.multiplier(step_features(observed, residual, update, projected, variance, power, anchor_rms))

    def refine(self, context, action, *, step_control=True, **options):
        return super().refine(context, action, step_rule=self.choose_step if step_control else None, **options)
