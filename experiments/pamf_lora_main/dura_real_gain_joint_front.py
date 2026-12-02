"""Estimate the DURA action on the same real-gain coarse waveform used by its priors."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main.dura_real_gain_coordinate_prior import (
    WIDTHS, phase_complement, projected_step, source_phase, unit, wave_risk,
)
from experiments.pamf_lora_main.dura_real_gain_coupled_solve import power
from experiments.pamf_lora_main.dura_real_gain_lifted_detail import LiftedRecovery, rms
from experiments.pamf_lora_main.dura_real_gain_observed_noise import NativeRecoveryEvidence
from experiments.pamf_lora_main.dura_real_gain_windowed_prior import limit_norm
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_reception_restore.models import Core
from experiments.pamf_restoration.models import complex_iq, pair, zero_output


BANDS = 16
STAGES = 2
MAX_GAIN = .6
LORA_EDIT = .10
WISIG_EDIT = .30
LORA_LIKELIHOOD_RATIO = .18
CLEAN_QUANTILE = .995
FRONT_LR = 5e-5
PRIOR_LR = 3e-4
GAIN_LR = 7e-4
COARSE_WEIGHT = .20
PROJECTION_WEIGHT = .25
VARIANCE_WEIGHT = .02
REGRET_WEIGHT = .50


class CoarseRealGain(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(4, 24, 5, padding=2, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(24, 24, 3, padding=1, padding_mode='circular'), nn.SiLU(),
            zero_output(nn.Conv1d(24, 1, 1)),
        )

    def forward(self, anchor, coarse, groups):
        count = len(anchor)
        anchor, coarse = (torch.fft.fft(x.reshape(count * groups, -1), norm='ortho')
                          for x in (anchor, coarse))
        delta = coarse - anchor
        first, second, edit = (power(x).unflatten(-1, (BANDS, -1)).mean(-1)
                                for x in (anchor, coarse, delta))
        energy = (first + second).mean(1, keepdim=True).clamp_min(1e-8)
        cross = (anchor.conj() * coarse).real.unflatten(-1, (BANDS, -1)).mean(-1)
        coherence = (cross / (first * second + 1e-12).sqrt()).clamp(-1., 1.)
        fields = torch.stack((*((x / energy).log1p() for x in (first, second, edit)), coherence), dim=1)
        gain = MAX_GAIN * self.network(fields).squeeze(1).sigmoid()
        update = torch.fft.ifft(gain.repeat_interleave(delta.shape[-1] // BANDS, dim=1) * delta, norm='ortho')
        return update.reshape(count, -1)


class JointFrontRecovery(NativeRecoveryEvidence):
    forward = LiftedRecovery.forward

    def __init__(self, original, anchor):
        super().__init__(original, anchor)
        self.groups = 8 if self.priors is None else 1
        self.fit_coarse = deepcopy(self.coarse).requires_grad_(True)
        self.fit_action = deepcopy(self.estimator).requires_grad_(True)
        self.gain = CoarseRealGain()
        if self.priors is None:
            self.prior_stages = nn.ModuleList(Core(incoming=9, widths=WIDTHS) for _ in range(STAGES))
        else:
            self.prior_stages = deepcopy(self.priors[-STAGES:]).requires_grad_(True)

    @torch.no_grad()
    def baseline(self, raw):
        scale, observed, received, coarse, action, variance, severity = self.observation(raw)
        anchor = (self.packet(raw)[0] if self.groups == 8 else
                  scale * self.posterior(observed, received, coarse, action, variance))
        return anchor, severity

    def restoration(self, raw, anchor, *, use_gain):
        scale = rms(raw).pow(self.scale_exponent)
        observed, reference = raw / scale, anchor / scale
        received = pair(observed)
        original_coarse = complex_iq(self.fit_coarse(received)) if use_gain else reference
        lora = self.groups > 1
        cap = LORA_EDIT if lora else WISIG_EDIT
        update = self.gain(reference, original_coarse, self.groups) if use_gain else torch.zeros_like(reference)
        if lora:
            update = phase_complement(update, reference, self.groups)
        coarse = reference + limit_norm(update, reference, cap)
        action, variance = self.fit_action(received, pair(coarse), variance_from_minimum=self.variance_from_minimum)
        noise = (variance.log().clamp(-16., 4.) / 8.)[:, None, None].expand(-1, 1, raw.shape[-1])
        current = coarse
        stages = []
        if lora:
            ratio = (SCALE**2 / variance[:, None]).clamp_max(LORA_LIKELIHOOD_RATIO)
            blocks = reference.unflatten(-1, (self.groups, -1))
            gauge = unit(blocks.gather(-1, blocks.abs().argmax(-1, keepdim=True))).conj()

        def rotate(wave, by):
            return (wave.unflatten(-1, (self.groups, -1)) * by).flatten(1)

        for layer in self.prior_stages:
            innovation = action.adjoint(observed - action(current))
            hint = innovation / (power(innovation).mean(-1, keepdim=True) / 2 + 1e-6).sqrt()
            fields = (observed, coarse, current, hint)
            normalized = tuple(rotate(x, gauge) for x in fields) if lora else fields
            proposal = SCALE * complex_iq(layer(torch.cat((*map(pair, normalized), noise), dim=1)))
            if lora:
                center = coarse + rotate(proposal, gauge.conj())
                rhs = center - current + ratio * innovation
                current = current + projected_step(action, reference, rhs, ratio, self.groups)
            else:
                current = reused_map(action, coarse + proposal, current, variance[:, None], innovation)
            current = reference + limit_norm(current - reference, reference, cap)
            stages.append(current)
        return tuple(stages), original_coarse, observed, reference, action, variance, scale

    def recover(self, raw):
        anchor, severity = self.baseline(raw)
        active = severity[:, None] > self.clean_limit

        def readout(gain):
            stages, _, _, reference, _, _, scale = self.restoration(raw, anchor, use_gain=gain)
            edit = scale * (stages[-1] - reference)
            return anchor + torch.where(active, edit, 0.)

        candidate, without_gain = readout(True), readout(False)
        dose = (candidate - anchor).norm(dim=-1, keepdim=True) / anchor.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return candidate, without_gain, anchor, dose


def training_loss(model, raw, anchor, clean):
    stages, coarse, observed, reference, action, variance, scale = model.restoration(raw, anchor, use_gain=True)
    expected = clean.repeat(3, 1) / scale
    if model.groups > 1:
        gauge = source_phase(expected, reference, model.groups)
        expected = (expected.unflatten(-1, (model.groups, -1)) * gauge).flatten(1)

    final_risk = wave_risk(stages[-1], expected)
    regret = F.relu(final_risk - wave_risk(reference, expected))
    fit = (.35 * wave_risk(stages[0], expected) + final_risk + REGRET_WEIGHT * regret).unflatten(0, (3, -1))
    practical, intact = fit[:2], fit[2]
    clean_edit = power(stages[-1] - reference).mean(1) / power(reference).mean(1).clamp_min(1e-8)
    clean_loss = .5 * (intact + clean_edit.unflatten(0, (3, -1))[2]).mean()

    error = power(observed - action(expected)).mean(1)
    projection = (error / power(observed).mean(1).clamp_min(1e-8)).mean()
    log_noise = (.5 * error.detach()).clamp(1e-8, 1.).log()
    noise_loss = F.smooth_l1_loss(variance.log(), log_noise)
    practical_loss = .5 * (practical.mean() + practical.amax(0).mean())
    auxiliary = COARSE_WEIGHT * wave_risk(coarse, expected).mean() + PROJECTION_WEIGHT * projection
    return clean_loss, practical_loss + auxiliary + VARIANCE_WEIGHT * noise_loss
