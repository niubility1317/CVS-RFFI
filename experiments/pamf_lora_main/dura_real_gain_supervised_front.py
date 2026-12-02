"""Jointly refit the WiSig front end under paired source physics and identity losses."""

from copy import deepcopy

import torch
from torch.nn import functional as F

from experiments.pamf_lora_main.dura_real_gain_echo_identity import EchoIdentityRecovery
from experiments.pamf_lora_main.dura_real_gain_stationary_prior import source_proposal_loss
from experiments.pamf_restoration.models import complex_iq, pair


COARSE_LR = 2e-5
ACTION_LR = 2e-5
COARSE_WEIGHT = .08
PROJECTION_WEIGHT = .12
VARIANCE_WEIGHT = .01


class SupervisedFrontRecovery(EchoIdentityRecovery):
    def __init__(self, original, anchor):
        super().__init__(original, anchor)
        self.guard_coarse = deepcopy(original.physical.coarse).requires_grad_(False)
        self.guard_estimator = deepcopy(original.physical.estimator).requires_grad_(False)

    @torch.no_grad()
    def observation_trust(self, observed, coarse, local, action, sigma):
        received = pair(observed)
        reference = self.guard_coarse(received)
        original_action, variance = self.guard_estimator(
            received, reference, variance_from_minimum=self.original.physical.variance_from_minimum)
        return super().observation_trust(observed, reference, local, original_action, variance)

    def condition_coarse(self, observed, coarse, local, action, trust, *, trace, sigma=None):
        return coarse, complex_iq(coarse) if trace else None


def fixed_front_control(candidate, *, restore_coarse=True, restore_action=True):
    control = deepcopy(candidate)
    if restore_coarse:
        control.original.physical.coarse.load_state_dict(candidate.guard_coarse.state_dict(), strict=True)
    if restore_action:
        control.original.physical.estimator.load_state_dict(candidate.guard_estimator.state_dict(), strict=True)
    return control.eval().requires_grad_(False)


def physical_loss(coarse, observed, clean, action, sigma):
    reference_energy = clean.abs().square().mean(-1).clamp_min(1e-8)
    observed_energy = observed.abs().square().mean(-1).clamp_min(1e-8)
    coarse_error = (coarse - clean).abs().square().mean(-1) / reference_energy
    error = (action(clean) - observed).abs().square().mean(-1)
    data_cost = (error / observed_energy).log1p().mean()
    noise_reference = (.5 * error.detach()).clamp(1e-8, 1.).log()
    variance_cost = F.smooth_l1_loss(sigma.log(), noise_reference)
    return COARSE_WEIGHT * coarse_error.mean() + PROJECTION_WEIGHT * data_cost + VARIANCE_WEIGHT * variance_cost


def training_endpoints(model, teacher, left, right, clean):
    batch = len(clean)
    restored, trace = model.recover(torch.cat((left, right, clean)), trace=True)
    wave = restored[0]
    proposals, scale, observed, action, sigma, _, coarse, extra_prior, _ = trace
    target = clean.repeat(3, 1) / scale
    prior_loss = source_proposal_loss(proposals, target, observed, action, sigma, batch, extra_prior=extra_prior)
    loss = prior_loss + physical_loss(coarse, observed, target, action, sigma)
    return wave.reshape(3, 1, batch, -1), teacher(wave).reshape(3, 1, batch, -1), loss
