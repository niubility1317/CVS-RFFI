"""Form local real-gain priors and apply bounded DURA corrections on native IQ."""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main.dura_real_gain_coupled_solve import (
    CoupledSolveRecovery, Observation, power,
)
from experiments.pamf_lora_main.dura_real_gain_lifted_detail import risk_detail, source_loss
from experiments.pamf_lora_main.dura_real_gain_observed_noise import FFT_SIZE, HOP, analysis, synthesis
from experiments.pamf_lora_main.dura_real_gain_unified_spectral_precision import rms
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_restoration.models import zero_output


BANDS = 8
STAGES = 2
MAX_GAIN = .35
MAX_PRIOR = .28
MAX_SOLVE_STEP = .035
MAX_EDIT = .30
SPECTRUM_WEIGHT = .30
PHASE_WEIGHT = .20
PAIR_WEIGHT = .15


def limit_norm(update, anchor, limit):
    cap = limit * anchor.norm(dim=-1, keepdim=True)
    scale = (cap / update.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp_max(1.)
    return scale * update


def band_mean(spectrum):
    return spectrum.unflatten(-2, (BANDS, FFT_SIZE // BANDS)).mean(-2)


class WindowedRealPrior(nn.Module):
    """Real coefficients act on each complex basis, including a phase direction."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(14, 32, 3, padding=1), nn.SiLU(),
            nn.Conv2d(32, 48, 3, padding=2, dilation=2), nn.SiLU(),
            nn.Conv2d(48, 32, 3, padding=1), nn.SiLU(),
            zero_output(nn.Conv2d(32, 7, 1)),
        )
        self.register_buffer('window', torch.hann_window(FFT_SIZE), persistent=False)

    def forward(self, obs, current, innovation):
        anchor = obs.anchor
        normalized = innovation * rms(anchor) / rms(innovation)
        fields = (anchor, obs.received-anchor, obs.coarse-anchor, obs.local-anchor,
                  normalized, current-anchor, 1j*anchor)
        count, length = anchor.shape
        spectrum = analysis(torch.stack(fields, dim=1).flatten(0, 1), self.window).unflatten(0, (count, len(fields)))
        energies = band_mean(power(spectrum))
        reference = energies[:, :1]
        scale = reference.mean((-1, -2), keepdim=True).clamp_min(1e-10)
        cross = band_mean((spectrum[:, :1].conj()*spectrum[:, 1:]).real)
        coherence = cross / (reference*energies[:, 1:]).clamp_min(1e-20).sqrt()
        severity = (obs.severity[:, None, None, None]/8).clamp(-3., 2.).expand(-1, 1, *energies.shape[-2:])
        inputs = torch.cat(((energies/scale).log1p(), coherence.clamp(-1., 1.), severity), dim=1)
        gain = self.network(inputs).tanh().repeat_interleave(FFT_SIZE//BANDS, dim=-2)*MAX_GAIN
        update = synthesis((gain*spectrum).sum(1).contiguous(), self.window, length)
        return anchor + limit_norm(update, anchor, MAX_PRIOR)


class WindowedPriorRecovery(CoupledSolveRecovery):
    def __init__(self, original, anchor):
        super().__init__(original, anchor)
        self.real_prior = WindowedRealPrior()

    def practical_solution(self, obs, action, *, coupled):
        """The paired diagnostic skips the additional physical correction in each stage."""
        current = obs.anchor
        for _ in range(STAGES):
            innovation = action.adjoint(obs.received-action(current))
            center = self.real_prior(obs, current, innovation)
            if coupled:
                at_center = action.adjoint(obs.received-action(center))
                solved = reused_map(action, center, center, obs.sigma[:, None], at_center)
                step = limit_norm(solved-center, obs.anchor, MAX_SOLVE_STEP)
                center = center + step
            current = obs.anchor + limit_norm(center-obs.anchor, obs.anchor, MAX_EDIT)
        return obs.scale*current


def waveform_risk(output, clean, window):
    goal = clean.expand_as(output)
    scale = rms(clean)
    waveform = power((output-goal)/scale).mean(-1)
    clean_spectrum = analysis(clean/scale, window).abs().log1p()
    output_spectrum = analysis((output/scale).flatten(0, 1), window).abs().log1p()
    spectrum = (output_spectrum.unflatten(0, output.shape[:2])-clean_spectrum).square().mean((-2, -1))
    curvature = risk_detail(output.flatten(0, 1), goal.flatten(0, 1)).unflatten(0, output.shape[:2])
    risk = waveform + SPECTRUM_WEIGHT*spectrum + PHASE_WEIGHT*curvature
    disagreement = power((output[0]-output[1])/scale).mean()
    return .5*(risk.mean()+risk.amax(0).mean()) + PAIR_WEIGHT*disagreement


def training_loss(model, obs, clean):
    full = Action(obs.kernel, obs.main, obs.image)
    intact = model.clean_solution(obs, full).unflatten(0, (3, len(clean)))
    anchors = (obs.scale*obs.anchor).unflatten(0, (3, len(clean)))
    clean_objective = source_loss(intact, clean, anchors)
    practical = Observation(*(x[:2*len(clean)] for x in obs))
    action = Action(practical.kernel, practical.main, practical.image)
    output = model.practical_solution(practical, action, coupled=True).unflatten(0, (2, len(clean)))
    return clean_objective, waveform_risk(output, clean, model.real_prior.window)
