"""Estimate a clean LoRa receive waveform from the other chirps in the packet."""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_restoration.models import pair

from .w24_observation_residual import CHIRP_POINTS, chirp_shape, nominal_chirp, split_local_quadrature


class LeaveOneOutChirpPrior(nn.Module):
    """Learn full complex signal and uncertainty from pooled peer features."""

    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Conv1d(2, 32, 9, padding=4), nn.SiLU(),
            nn.Conv1d(32, 32, 7, dilation=4, padding=12), nn.SiLU(),
            nn.Conv1d(32, 32, 7, dilation=16, padding=48), nn.SiLU(),
        )
        self.decode = nn.Sequential(
            nn.Conv1d(67, 32, 7, padding=3), nn.SiLU(),
            nn.Conv1d(32, 3, 1),
        )
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)
        chirps = torch.arange(8)
        distance = (chirps[:, None] - chirps[None]).abs()
        adjacent = (distance > 0).float() / (1 + distance)
        self.register_buffer('adjacent', adjacent / adjacent.sum(-1, keepdim=True), persistent=False)

    def forward(self, aligned):
        features = self.encode(pair(aligned.flatten(0, 1))).unflatten(0, aligned.shape[:2])
        # Compute cross-fitted sums directly. The diagonal weight is exactly zero.
        local = torch.einsum('jk,bkct->bjct', self.adjacent, features)
        global_weights = (self.adjacent > 0).to(features.dtype) / (features.shape[1] - 1)
        common = torch.einsum('jk,bkct->bjct', global_weights, features)
        peer = torch.einsum('jk,bkt->bjt', global_weights.to(aligned.dtype), aligned)
        energy = torch.einsum('jk,bkt->bjt', global_weights, aligned.abs().square())
        spread = (energy - peer.abs().square()).clamp_min(0)
        context = torch.stack((peer.real, peer.imag, spread.log1p()), dim=-2)
        decoded = self.decode(torch.cat((local, common, context), dim=-2).flatten(0, 1))
        re, im, log_variance = decoded.unflatten(0, aligned.shape[:2]).unbind(2)
        prior = peer + .5 * torch.complex(re.tanh(), im.tanh())
        return prior, .015 + F.softplus(log_variance.clamp(-8, 8))


class WienerPeerSignalPrior(nn.Module):
    """Use the within-packet prior for bounded phase edits after frozen R31."""

    def __init__(self, parent):
        super().__init__()
        self.parent = parent.eval().requires_grad_(False)
        self.register_buffer('chirp', nominal_chirp(), persistent=False)
        time = (torch.arange(CHIRP_POINTS) - (CHIRP_POINTS - 1) / 2) / CHIRP_POINTS
        self.register_buffer('time', time, persistent=False)
        gate = nn.Sequential(
            nn.Conv1d(8, 24, 9, padding=4), nn.SiLU(),
            nn.Conv1d(24, 24, 7, dilation=4, padding=12), nn.SiLU(),
            nn.Conv1d(24, 1, 1),
        )
        nn.init.zeros_(gate[-1].weight)
        nn.init.zeros_(gate[-1].bias)
        self.refinement = nn.ModuleDict({'prior': LeaveOneOutChirpPrior(), 'gate': gate})

    @torch.no_grad()
    def parent_terms(self, observed, predicted_received):
        removed, _, log_variance = self.parent.residual_and_baseline(observed, predicted_received)
        return removed, log_variance

    def dechirp(self, waveform):
        return waveform.unflatten(-1, (8, CHIRP_POINTS)) * self.chirp.conj()

    def carrier_frame(self, baseline):
        dechirped = self.dechirp(baseline)
        spectrum = torch.fft.fft(dechirped, norm='ortho')
        peak = spectrum.abs().argmax(-1, keepdim=True)
        left, center, right = (spectrum.gather(-1, (peak + k) % CHIRP_POINTS) for k in (-1, 0, 1))
        curvature = 2 * center - left - right
        fraction = ((left - right) * curvature.conj()).real / curvature.abs().square().clamp_min(1e-12)
        # A signed bin is required for continuous phase at fractional offsets.
        bins = (peak + CHIRP_POINTS // 2) % CHIRP_POINTS - CHIRP_POINTS // 2
        phase = (2 * torch.pi) * (bins + fraction.clamp(-.5, .5)) * self.time
        carrier = torch.polar(torch.ones_like(phase), phase)
        amplitude = (dechirped * carrier.conj()).mean(-1, keepdim=True)
        gain = amplitude.abs()
        unit = torch.where(gain > 1e-8, amplitude / gain.clamp_min(1e-8), 1.)
        return carrier * unit * gain.clamp_min(.05), gain

    @staticmethod
    def phase_target(edit, baseline):
        return chirp_shape(split_local_quadrature(edit, baseline)[1], baseline)

    def correction(self, observed, predicted_received, removed, log_variance):
        baseline = observed - removed
        frame, gain = self.carrier_frame(baseline)
        aligned, retained, predicted = (self.dechirp(z) / frame for z in (observed, baseline, predicted_received))
        prior, uncertainty = self.refinement['prior'](aligned)
        noise = log_variance.exp()[:, None, None] / gain.clamp_min(.05).square()
        innovation = retained - prior
        features = torch.stack((
            innovation.real.asinh(), innovation.imag.asinh(),
            (aligned - retained).abs().log1p(), (retained - predicted).abs().log1p(),
            uncertainty.log1p(), noise.expand_as(uncertainty).log1p(),
            retained.abs().log1p(), prior.abs().log1p(),
        ), dim=-2)
        raw_blend = self.refinement['gate'](features.flatten(0, 1)).reshape_as(uncertainty)
        # Keep uncertain individual samples on R31 and use the repeated signal
        # only when its estimated uncertainty is smaller than observation noise.
        proposal = (innovation * (noise / (noise + uncertainty)) * frame * self.chirp).flatten(-2)
        raw_blend = raw_blend.flatten(-2)
        edit = self.phase_target(proposal * raw_blend.clamp(0, 1), baseline)
        return edit, prior, uncertainty, frame, raw_blend, proposal

    def removed_delta(self, observed, predicted_received, removed, log_variance, *, geometry=None):
        return self.correction(observed, predicted_received, removed, log_variance)[0]

    def forward(self, observed, predicted_received):
        removed, variance = self.parent_terms(observed, predicted_received)
        return removed + self.removed_delta(observed, predicted_received, removed, variance)
