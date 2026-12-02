"""Two learned prior increments relative to the same frozen observation solve."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main.dura_real_gain_stage_conditioning import BANDS
from experiments.pamf_lora_main.dura_real_gain_stage_trust import calibrated_trust, packet_features
from experiments.pamf_lora_main.dura_real_gain_unified_spectral_precision import rms
from experiments.pamf_reception_restore.models import Core
from experiments.pamf_restoration.models import complex_iq, pair, zero_output
from experiments.pamf_uncertainty_restore.models import weighted_map


RMS_EDIT_LIMIT = .50
TRUST_BUFFERS = ('feature_center', 'feature_direction', 'clean_limit', 'score_width')


class Observation(NamedTuple):
    observed: torch.Tensor
    coarse: torch.Tensor
    local: torch.Tensor
    scale: torch.Tensor
    variance: torch.Tensor
    kernel: torch.Tensor
    main: torch.Tensor
    image: torch.Tensor
    solution: torch.Tensor
    anchor: torch.Tensor
    strength: torch.Tensor

    def take(self, indices):
        return Observation(*(value[indices] for value in self))


class IncrementPrior(nn.Module):
    def __init__(self, widths=(16, 24, 32, 48)):
        super().__init__()
        self.temporal = Core(incoming=11, widths=widths)
        self.gain = nn.Sequential(nn.Conv1d(5, 24, 5, padding=2, padding_mode='circular'), nn.SiLU(),
                                  zero_output(nn.Conv1d(24, 2, 1)))

    def forward(self, observed, coarse, current, local, adjoint, log_variance, *, spectral=True):
        scale = rms(observed)
        innovation = adjoint / rms(adjoint)
        signals = (observed, coarse, current, local - current)
        features = torch.cat([*(pair(value / scale) for value in signals), pair(innovation), log_variance], dim=1)
        temporal = scale * complex_iq(self.temporal(features))
        if not spectral:
            return temporal

        spectra = torch.fft.fft(torch.stack((current, local - current, scale * innovation), dim=1), norm='ortho')
        stride = current.shape[-1] // BANDS
        power = F.avg_pool1d(spectra.abs().square(), stride)
        relative = (power / power[:, :1].mean(-1, keepdim=True).clamp_min(1e-12)).log1p()
        cross = F.avg_pool1d((spectra[:, :1].conj() * spectra[:, 1:]).real, stride)
        alignment = (cross / (power[:, :1] * power[:, 1:]).clamp_min(1e-24).sqrt()).clamp(-1., 1.)
        gain = self.gain(torch.cat((relative, alignment), dim=1))
        weights = .5 * F.interpolate(gain, size=current.shape[-1], mode='linear', align_corners=False).tanh()
        spectral = torch.fft.ifft((weights * spectra[:, 1:]).sum(1), norm='ortho')
        return temporal + spectral


class ObservationIncrement(nn.Module):
    """A native IQ restorer with an exact neutral initialization on either anchor."""

    def __init__(self, source):
        super().__init__()
        self.anchor_type = source.anchor
        physical = source.original.physical
        self.packet = source.original.packet.requires_grad_(False).eval()
        self.coarse = physical.coarse.requires_grad_(False).eval()
        self.estimator = physical.estimator.requires_grad_(False).eval()
        for name in ('scale_exponent', 'variance_from_minimum'):
            self.register_buffer(name, getattr(physical, name).detach().clone())
        for name in TRUST_BUFFERS:
            self.register_buffer(name, getattr(source, name).detach().clone())
        self.priors = nn.ModuleList(IncrementPrior() for _ in range(2))

    @torch.no_grad()
    def observe(self, raw):
        local, _ = self.packet(raw)
        scale = rms(raw).pow(self.scale_exponent)
        observed = raw / scale
        received = pair(observed)
        coarse_iq = self.coarse(received)
        action, variance = self.estimator(received, coarse_iq, variance_from_minimum=self.variance_from_minimum)
        coarse = complex_iq(coarse_iq)
        normalized = local / scale
        solution = weighted_map(action, observed, coarse, variance, steps=2, initial=coarse)
        anchor = local if self.anchor_type == 'real_gain' else scale * solution
        features = packet_features(observed, coarse_iq, normalized, action, variance)
        trust = calibrated_trust(features, self.feature_center, self.feature_direction, self.clean_limit, self.score_width)
        strength = trust[:, None].clamp(0., 1.).sqrt()
        return (Observation(observed, coarse, normalized, scale, variance, action.kernel, action.main, action.image,
                            solution, anchor, strength), action)

    def refine(self, context, action):
        observed, coarse, local, scale, variance = context[:5]
        state = context.anchor / scale
        budget = RMS_EDIT_LIMIT * rms(state)
        log_variance = (variance.log().clamp(-16, 4) / 8)[:, None, None].expand(-1, 1, observed.shape[-1])
        proposal = coarse
        stages = []
        for prior in self.priors:
            adjoint = action.adjoint(observed - action(state))
            proposal = proposal + context.strength * prior(observed, coarse, state, local, adjoint, log_variance)
            solution = weighted_map(action, observed, proposal, variance, steps=2, initial=coarse)
            edit = solution - context.solution
            bounded = edit * (budget / rms(edit)).clamp_max(1.)
            native = context.anchor + scale * bounded
            state = native / scale
            stages.append(native)
        return (*stages, context.anchor)

    def forward(self, received, *, readout=False):
        paired = received.ndim == 3
        if paired:
            if received.shape[1:] != (2, 256) or received.dtype != torch.float32:
                raise ValueError('Expected native float32 WiSig I/Q [B,2,256]')
            received = complex_iq(received)
        elif received.ndim != 2 or received.shape[1:] != (8192,) or received.dtype != torch.complex64:
            raise ValueError('Expected native complex64 LoRa I/Q [B,8192]')
        if not len(received):
            raise ValueError('Expected a nonempty native packet batch')
        stages = self.refine(*self.observe(received))
        if paired:
            stages = tuple(pair(stage) for stage in stages)
        return stages if readout else stages[1]
