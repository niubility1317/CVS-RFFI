"""Multiscale IQ priors, real spectral gain, and two native posterior solves."""

import torch
from torch import nn

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main.dura_real_gain_coupled_solve import Observation, packet_observation, power
from experiments.pamf_lora_main.dura_real_gain_inverse_prior import shape_edit
from experiments.pamf_lora_main.dura_real_gain_joint_native import RealSpectralFront
from experiments.pamf_lora_main.dura_real_gain_lifted_detail import ROUTING, risk_detail
from experiments.pamf_lora_main.dura_real_gain_observed_noise import NativeRecoveryEvidence
from experiments.pamf_reception_restore.models import Core
from experiments.pamf_restoration.models import complex_iq, pair, zero_output


WIDTHS = (16, 24, 40, 56)
STAGES = 2
GAIN_RANGE = 1.5
RATIO_CAP = 2.
LIKELIHOOD_BIAS = -2.
DETAIL_WEIGHT = .15
SPECTRUM_WEIGHT = .10
PAIR_WEIGHT = .10
FIRST_STAGE_WEIGHT = .30


class FullPosteriorPrior(nn.Module):
    def __init__(self):
        super().__init__()
        self.centers = nn.ModuleList(Core(incoming=11, widths=WIDTHS) for _ in range(STAGES))
        self.gain = RealSpectralFront(GAIN_RANGE)
        self.likelihood = zero_output(nn.Linear(3, STAGES))
        nn.init.constant_(self.likelihood.bias, LIKELIHOOD_BIAS)

    def forward(self, obs, action, *, with_gain):
        current = obs.anchor
        logvar = obs.sigma.log().clamp(-16., 4.) / 8.
        innovation = action.adjoint(obs.received - action(current))
        anchor_error = power(innovation).mean(-1) / power(obs.anchor).mean(-1).clamp_min(1e-8)
        cues = torch.stack((logvar, (obs.severity / 8.).clamp(-3., 2.), anchor_error.log1p()), dim=1)
        ratio = (SCALE**2 / obs.sigma).clamp_max(RATIO_CAP)[:, None] * self.likelihood(cues).sigmoid()
        noise = logvar[:, None, None].expand(-1, 1, current.shape[-1])
        outputs = []
        for stage, core in enumerate(self.centers):
            residual = pair(innovation)
            residual = residual / (residual.square().mean((1, 2), keepdim=True) + 1e-6).sqrt()
            features = torch.cat((pair(obs.received), pair(obs.coarse), pair(obs.anchor),
                                  pair(current), residual, noise), dim=1)
            center = obs.anchor + SCALE * complex_iq(core(features))
            if with_gain:
                center = self.gain(center)
            weight = ratio[:, stage:stage + 1]
            rhs = center - current + weight * innovation
            current = current + shape_edit(action, rhs, weight)
            outputs.append(current)
            if stage + 1 < STAGES:
                innovation = action.adjoint(obs.received - action(current))
        return outputs


class FullPosteriorRecovery(NativeRecoveryEvidence):
    packet_observation = packet_observation

    def __init__(self, original, anchor):
        super().__init__(original, anchor)
        self.real_prior = FullPosteriorPrior()

    def recover(self, raw, *, compare=True):
        obs, anchor = self.packet_observation(raw, return_native=True)
        action = Action(obs.kernel, obs.main, obs.image)
        active = obs.severity[:, None] > self.clean_limit
        fallback = raw if self.priors is not None else anchor
        solution = self.real_prior(obs, action, with_gain=True)[-1]
        output = torch.where(active, anchor + obs.scale * (solution - obs.anchor), fallback)
        if not compare:
            return output
        without_gain = self.real_prior(obs, action, with_gain=False)[-1]
        ablation = torch.where(active, anchor + obs.scale * (without_gain - obs.anchor), fallback)
        dose = (output - anchor).norm(dim=-1, keepdim=True) / anchor.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return output, ablation, anchor, dose

    def forward(self, received, *, return_parts=False, routing=ROUTING):
        wisig = self.priors is not None
        shape, dtype = ((2, 256), torch.float32) if wisig else ((8192,), torch.complex64)
        if received.shape[1:] != shape or received.dtype != dtype or not len(received) or routing != ROUTING:
            raise ValueError('Expected a nonempty registered native IQ batch')
        raw = complex_iq(received) if wisig else received
        if not return_parts:
            output = self.recover(raw, compare=False)
            return pair(output) if wisig else output
        output, ablation, anchor, dose = self.recover(raw)
        waves = (output, ablation, anchor)
        return (*(pair(wave) for wave in waves), dose) if wisig else (*waves, dose)


def training_loss(model, obs, clean):
    count = len(clean)
    practical = Observation(*(x[:2 * count] for x in obs))
    action = Action(practical.kernel, practical.main, practical.image)
    first, output = model.real_prior(practical, action, with_gain=True)
    reference = clean.repeat(2, 1) / practical.scale
    energy = power(reference).mean(-1).clamp_min(1e-8)
    error = (FIRST_STAGE_WEIGHT * power(first - reference).mean(-1)
             + power(output - reference).mean(-1)) / energy
    target_spectrum = torch.fft.fft(reference, norm='ortho').abs().log1p()
    candidate_spectrum = torch.fft.fft(output, norm='ortho').abs().log1p()
    spectrum_error = (candidate_spectrum - target_spectrum).square().mean(-1)
    risk = error + DETAIL_WEIGHT * risk_detail(output, reference) + SPECTRUM_WEIGHT * spectrum_error
    risk = risk.unflatten(0, (2, count))
    left, right = (practical.scale * output).unflatten(0, (2, count))
    consistency = (power(left - right).mean(-1) / power(clean).mean(-1).clamp_min(1e-8)).mean()
    objective = .5 * (risk.mean() + risk.amax(0).mean()) + PAIR_WEIGHT * consistency
    return objective.new_zeros(()), objective


def practical_probe(model):
    prior = model.real_prior
    return (*(core.out.weight for core in prior.centers), prior.gain.network[-1].weight, prior.likelihood.weight)
