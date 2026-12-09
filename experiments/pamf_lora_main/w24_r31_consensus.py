"""Separate the received LoRa packet into a signal and a noise realization."""

from typing import NamedTuple

import torch
from torch import nn

from .w24_observation_residual import CHIRP_POINTS, nominal_chirp
from .w24_r31_fixed_dose import redirect_edit
from .w24_r31_native_transfer import realize_edit
from .w24_r31_native_unroll import JointTemporalPrior
from .w24_r31_packet_spectral import OverlapFrame
from .w24_r31_wavelet import carrier_frame


CONSENSUS_ARMS = {
    'native_consensus_alternating': '20261209-phase1-lora-dura-r31-consensus-alternating-s2026120773-r01',
    'native_consensus_dual': '20261209-phase1-lora-dura-r31-consensus-dual-s2026120773-r01',
}
CONSENSUS_PARENT = 'native_spectral_bias_redraw'
CONSENSUS_MODES = ('nominal', 'first_matched', 'final_matched', 'final_native')
CONSENSUS_OBJECTIVE = 'r174_signal_noise_consensus_v1'
CONSENSUS_STAGES = 3


class ConsensusStage(NamedTuple):
    signal: torch.Tensor
    noise: torch.Tensor
    gap: torch.Tensor
    projected_signal: torch.Tensor


def iq_fields(*waves):
    parts = (part for wave in waves for part in (wave.real, wave.imag))
    return torch.stack(tuple(parts), dim=2).asinh()


class NativeNoiseProximal(nn.Module):
    """Estimate complex noise in overlapping time-frequency tiles."""

    def __init__(self):
        super().__init__()
        self.frame = OverlapFrame()
        self.mix = nn.Sequential(
            nn.Conv2d(8, 16, 3, padding=1), nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=2, dilation=2, groups=4), nn.SiLU(),
            nn.Conv2d(16, 2, 1),
        )
        nn.init.normal_(self.mix[-1].weight, std=.003)
        nn.init.zeros_(self.mix[-1].bias)

    def forward(self, proposal, previous, signal, received):
        waves = (self.frame.analysis(wave) for wave in (proposal, previous, signal, received))
        fields = iq_fields(*waves).flatten(0, 1)
        real, imag = self.mix(fields).tanh().unflatten(0, proposal.shape[:2]).unbind(2)
        return proposal + self.frame.synthesis(torch.complex(real, imag))


class SignalNoiseConsensus(nn.Module):
    """Alternate native signal and local spectral noise updates at a single observation."""

    def __init__(self, *, dual_feedback):
        super().__init__()
        self.dual_feedback = dual_feedback
        self.signal = JointTemporalPrior(channels=11)
        self.noise = NativeNoiseProximal()
        self.register_buffer('chirp', nominal_chirp(), persistent=False)

    @staticmethod
    def align(wave, carrier, sigma):
        return wave.unflatten(-1, (-1, CHIRP_POINTS)) * carrier.conj() / sigma

    @staticmethod
    def native(wave, carrier, sigma):
        return (wave * carrier * sigma).flatten(-2)

    def separate(self, innovation, context, anchor):
        signal = torch.zeros_like(innovation)
        noise = innovation
        dual = torch.zeros_like(innovation)
        stages = []
        for index in range(CONSENSUS_STAGES):
            signal_input = innovation - noise - dual
            cues = iq_fields(signal_input, signal, innovation, context, anchor)
            step = torch.full_like(cues[:, :, :1], index / (CONSENSUS_STAGES - 1))
            real, imag, scale_real, scale_imag = self.signal(torch.cat((cues, step), dim=2)).tanh().unbind(2)
            scale = torch.complex(scale_real, scale_imag)
            signal = signal_input + torch.complex(real, imag) + .5 * scale * signal_input
            noise_input = innovation - signal - dual
            noise = self.noise(noise_input, noise, signal, innovation)
            gap = signal + noise - innovation
            if self.dual_feedback:
                dual = dual + gap
            # Euclidean projection of (signal, noise) onto signal + noise = innovation.
            stages.append(ConsensusStage(signal, noise, gap, signal - .5 * gap))
        return tuple(stages)

    def forward(self, inputs, nominal, origin):
        observed, anchor, base, old, radius, active = inputs
        carrier, sigma = carrier_frame(observed, base, self.chirp)
        reference = base + nominal
        innovation = self.align(observed - reference, carrier, sigma)
        context = self.align(reference, carrier, sigma)
        anchor_difference = self.align(anchor - reference, carrier, sigma)
        stages = self.separate(innovation, context, anchor_difference)
        early, late = (self.native(stages[index].projected_signal, carrier, sigma) for index in (0, -1))
        nominal_ray = nominal - origin
        matched_early = redirect_edit(nominal_ray + early, origin, nominal, base, old, radius, active)
        matched_late = redirect_edit(nominal_ray + late, origin, nominal, base, old, radius, active)
        native_late = realize_edit(nominal + late, base, old, radius, active)
        return (nominal, matched_early, matched_late, native_late), stages, carrier, sigma


def packet_mse(wave):
    return wave.abs().square().flatten(1).mean(-1)


def consensus_losses(aperture, inputs, exact, feasible, nominal, origin, result, *, components=True):
    observed, _, base, old, radius, active = inputs
    outputs, stages, carrier, sigma = result
    exact_signal = SignalNoiseConsensus.align(exact - nominal, carrier, sigma)
    exact_noise = SignalNoiseConsensus.align(observed - (base + exact), carrier, sigma)
    signal_power = packet_mse(exact_signal).clamp_min(.05)
    noise_power = packet_mse(exact_noise).clamp_min(.05)
    component_errors = []
    stage_costs = []
    for stage in stages:
        signal_error = packet_mse(stage.signal - exact_signal) / signal_power
        noise_error = packet_mse(stage.noise - exact_noise) / noise_power
        agreement = packet_mse(stage.gap) / noise_power
        component_errors.extend((signal_error, noise_error, agreement))
        stage_costs.append(.5 * (signal_error + noise_error) + .1 * agreement)
    errors = tuple(packet_mse(aperture(edit - exact)) for edit in outputs)
    metrics = torch.stack((*errors, *component_errors), dim=-1)
    if not components:
        return metrics
    matched_teacher = redirect_edit(exact - origin, origin, nominal, base, old, radius, active)
    edit_errors = [packet_mse(aperture(edit - teacher)) for edit, teacher in
                   zip(outputs[1:], (matched_teacher, matched_teacher, feasible), strict=True)]
    reference_error = errors[0].clamp_min(1e-5)
    endpoint_risk = (.2 * edit_errors[0] + .4 * edit_errors[1] + .4 * edit_errors[2]) / reference_error
    component_risk = .2 * stage_costs[0] + .3 * stage_costs[1] + .5 * stage_costs[2]
    risk = .55 * endpoint_risk + .45 * component_risk
    return (risk * active).sum() / active.sum().clamp_min(1), metrics
