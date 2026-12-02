"""Jointly learn the four source echo doses and the WiSig DURA trajectory."""

import math

import torch
from torch import nn

from experiments.pamf_lora_main.dura_real_gain_stage_echo import (
    EchoAction, EchoRecalibratedRecovery, LAGS, reflect_indices,
)


ECHO_INITIAL_DOSE = .25
ECHO_LR = .004
CLEAN_TRUST_LIMIT = .015
FULL_TRUST = .35


class EchoIdentityRecovery(EchoRecalibratedRecovery):
    def __init__(self, original, anchor):
        if anchor != 'posterior':
            raise ValueError('The original real-gain-anchor route uses EchoRecalibratedRecovery')
        super().__init__(original, anchor)
        # This keeps the frozen analytic phase and original absolute echo bound.
        initial = math.log(ECHO_INITIAL_DOSE / (1. - ECHO_INITIAL_DOSE))
        self.echo_dose = nn.ParameterList([nn.Parameter(torch.full((len(LAGS),), initial))])

    def observation_action(self, observed, coarse, local, action, sigma, trust):
        indices = reflect_indices(observed.shape[-1], observed.device)
        coefficients = self.propose_echo(observed, coarse, local, action, sigma, trust, indices)
        transfer = self.echo_transfer * self.echo_dose[0].sigmoid()
        return EchoAction(action, indices, coefficients * transfer)

    def refine_output(self, output, local, scale, observed, action, sigma, trust, *, trace):
        amount = ((trust.squeeze(-1) - CLEAN_TRUST_LIMIT) / (FULL_TRUST - CLEAN_TRUST_LIMIT)).clamp(0., 1.)
        received = scale * observed
        result = received + amount * (output - received)
        result = torch.where(amount == 1., output, result)
        return result, output if trace else None
