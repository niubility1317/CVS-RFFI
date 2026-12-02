"""Fit a new native Practical anchor with real gain in the first physical stage."""

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_action_restore.models import KERNEL_LENGTH, SCALE
from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main.dura_real_gain_coupled_solve import CoupledSolveRecovery, power
from experiments.pamf_lora_main.dura_real_gain_lifted_detail import risk_detail, source_loss
from experiments.pamf_lora_main.dura_real_gain_unified_spectral_precision import rms
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_reception_restore.models import Core
from experiments.pamf_restoration.models import complex_iq, pair, zero_output


WIDTHS = (24, 40, 64)
STAGES = 2
SPECTRAL_RANGE = 4.
MIN_VARIANCE = .002
MAX_VARIANCE = .70
GEOMETRY_WEIGHT = .12
VARIANCE_WEIGHT = .02
PHASE_WEIGHT = .20
SPECTRUM_WEIGHT = .06
PAIR_WEIGHT = .15


class RealSpectralFront(nn.Module):
    """Learn a positive real gain per bin without changing the bin's phase."""

    def __init__(self, gain_range=SPECTRAL_RANGE):
        super().__init__()
        self.log_range = math.log(gain_range)
        self.network = nn.Sequential(
            nn.Conv1d(3, 24, 7, padding=3, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(24, 24, 9, padding=4, padding_mode='circular'), nn.SiLU(),
            zero_output(nn.Conv1d(24, 1, 1)),
        )

    def forward(self, received):
        spectrum = torch.fft.fft(received, norm='ortho')
        energy = power(spectrum).log1p()
        pad = F.pad(energy[:, None], (4, 4), mode='circular')
        smoothed = F.avg_pool1d(pad, 9, stride=1).squeeze(1)
        mirror = energy.flip(-1).roll(1, dims=-1)
        inputs = torch.stack((energy, smoothed, mirror), dim=1)
        gain = torch.exp(self.log_range*self.network(inputs).squeeze(1).tanh())
        update = torch.fft.ifft((gain-1.)*spectrum, norm='ortho')
        return received + update


class JointActionEstimator(nn.Module):
    """One native R07 action from received IQ and the learned coarse proposal."""

    def __init__(self):
        super().__init__()
        self.core = Core(incoming=4, outgoing=4, widths=WIDTHS)
        self.global_head = zero_output(nn.Linear(WIDTHS[-1], 2*KERNEL_LENGTH+1))
        impulse = torch.zeros(KERNEL_LENGTH)
        impulse[0] = 1.
        self.register_buffer('impulse', impulse)

    def forward(self, received, coarse):
        layers = self.core.encoder(torch.cat((received, coarse), dim=1))
        value = layers[-1]
        coefficients = self.global_head(value.mean(-1))
        real, imag, variance = torch.split(coefficients, (KERNEL_LENGTH, KERNEL_LENGTH, 1), dim=-1)
        kernel = torch.complex(self.impulse + .25*real.tanh(), .25*imag.tanh())
        kernel = kernel / kernel.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        for block, skip in zip(self.core.decode, layers[-2::-1], strict=True):
            value = F.interpolate(value, size=skip.shape[-1], mode='linear', align_corners=False)
            value = block(torch.cat((value, skip), dim=1))
        amplitude, phase, i, q = self.core.out(value).tanh().unbind(1)
        main = torch.polar(torch.exp(math.log(4.)*amplitude), math.pi*phase)
        image = .25*torch.complex(i, q)
        sigma = MIN_VARIANCE + (MAX_VARIANCE-MIN_VARIANCE)*torch.sigmoid(variance-2.)
        return Action(kernel, main, image), sigma.squeeze(1)


class Trajectory(NamedTuple):
    scale: torch.Tensor
    observed: torch.Tensor
    coarse: torch.Tensor
    first_center: torch.Tensor
    first_update: torch.Tensor
    final_center: torch.Tensor
    final: torch.Tensor
    action: Action
    sigma: torch.Tensor


class JointNativePractical(nn.Module):
    """Shared R02, R07 and two-stage inverse, independently initialized per data set."""

    def __init__(self):
        super().__init__()
        self.gain = RealSpectralFront()
        self.coarse = Core(incoming=4, widths=WIDTHS)
        self.estimator = JointActionEstimator()
        self.priors = nn.ModuleList(Core(incoming=10, widths=WIDTHS) for _ in range(STAGES))

    def forward(self, raw, *, with_gain=True):
        scale = rms(raw)
        observed = raw / scale
        y = pair(observed)
        spectral = self.gain(observed) if with_gain else observed
        coarse = spectral + SCALE*complex_iq(self.coarse(torch.cat((y, pair(spectral)), dim=1)))
        coarse_iq = pair(coarse)
        action, sigma = self.estimator(y, coarse_iq)
        logvar = (sigma.log().clamp(-16., 4.)/8.)[:, None, None].expand(-1, 1, raw.shape[-1])
        current = coarse
        centers, updates = [], []
        for index, core in enumerate(self.priors):
            innovation = action.adjoint(observed-action(current))
            feature = pair(innovation)
            feature = feature/(feature.square().mean((1, 2), keepdim=True)+1e-6).sqrt()
            stage = torch.full_like(logvar, index/(STAGES-1))
            inputs = torch.cat((y, coarse_iq, pair(current), feature, logvar, stage), dim=1)
            center = coarse + SCALE*complex_iq(core(inputs))
            current = reused_map(action, center, current, sigma[:, None], innovation)
            centers.append(center)
            updates.append(current)
        return Trajectory(scale, observed, coarse, centers[0], updates[0], centers[-1], updates[-1], action, sigma)


class JointNativeRecovery(CoupledSolveRecovery):
    """Retain the same low-noise adapter and use a completely new Practical block."""

    def __init__(self, original, anchor):
        super().__init__(original, anchor)
        self.real_prior = JointNativePractical()

    def practical_solution(self, obs, action, *, coupled):
        raw = obs.scale*obs.received
        trace = self.real_prior(raw, with_gain=coupled)
        return trace.scale*trace.final


def supervised_trajectory(trace, clean):
    reference = clean/trace.scale
    reference_power = power(reference).mean(-1).clamp_min(1e-8)
    outputs = torch.stack((trace.coarse, trace.first_center, trace.first_update, trace.final_center, trace.final))
    error = power(outputs-reference).mean(-1)/reference_power
    final_wave = trace.scale*trace.final
    curvature = risk_detail(final_wave, clean)
    recovered_spectrum = torch.fft.fft(trace.final, norm='ortho').abs().log1p()
    reference_spectrum = torch.fft.fft(reference, norm='ortho').abs().log1p()
    spectral = (recovered_spectrum-reference_spectrum).square().mean(-1)
    residual = trace.observed - trace.action(reference)
    geometry = power(residual).mean(-1)
    target_variance = (.5*geometry.detach()).clamp(MIN_VARIANCE, MAX_VARIANCE)
    variance = F.smooth_l1_loss(trace.sigma.log(), target_variance.log(), reduction='none')
    stage_loss = .10*error[0] + .20*error[1] + .30*error[2] + .20*error[3] + error[4]
    return (stage_loss + PHASE_WEIGHT*curvature + SPECTRUM_WEIGHT*spectral
            + GEOMETRY_WEIGHT*geometry + VARIANCE_WEIGHT*variance), final_wave


def training_loss(model, obs, clean):
    frozen_action = Action(obs.kernel, obs.main, obs.image)
    intact = model.clean_solution(obs, frozen_action).unflatten(0, (3, len(clean)))
    anchors = (obs.scale*obs.anchor).unflatten(0, (3, len(clean)))
    clean_objective = source_loss(intact, clean, anchors)
    candidate = model.real_prior(obs.scale*obs.received)
    risk, output = supervised_trajectory(candidate, clean.repeat(3, 1))
    paired_risk = risk.unflatten(0, (3, len(clean)))
    left, right, _ = output.unflatten(0, (3, len(clean))).unbind(0)
    disagreement = power((left-right)/rms(clean)).mean()
    practical = .5*(paired_risk[:2].mean()+paired_risk[:2].amax(0).mean())
    return clean_objective, practical + .50*paired_risk[2].mean() + PAIR_WEIGHT*disagreement


def practical_probe(model):
    block = model.real_prior
    return (block.gain.network[-1].weight, block.coarse.out.weight, block.estimator.core.out.weight,
            block.estimator.global_head.weight, *(prior.out.weight for prior in block.priors))
