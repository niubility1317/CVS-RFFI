"""Source-supervised receive-waveform denoising and real-linear DURA inversion."""

from math import log
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_action_restore.operators import Action
from experiments.pamf_reception_restore.models import Core

from .observation_gain import rms, zero_head
from .shared_iq_restorer import channels, observation_precision, power, proximal, unpack
from .shared_scratch_model import PacketActionEstimator


ARMS = ("one_way", "two_way", "refined")
BANDS = 8
GAIN_LIMITS = (-.75, .5)
RHO = .01
SOLVE_STRENGTH = .7
CG_STEPS = 2


def repeat_context(iq):
    """Use overlap-normalized autocorrelation and averaged paired-frame spectra."""
    n = iq.shape[-1]
    index = torch.arange(n, device=iq.device)
    lags = index[8:n // 2 + 1]
    corr = torch.fft.ifft(torch.fft.fft(iq, n=2 * n).abs().square())[:, lags]
    energy = F.pad(iq.abs().square().cumsum(-1), (1, 0))
    coherence = (corr.abs() / (energy[:, n - lags] * (energy[:, -1:] - energy[:, lags]))
                 .clamp_min(1e-9).sqrt()).clamp(max=1.)
    best = coherence.argmax(-1, keepdim=True)
    lag = lags[best]
    phase = corr.gather(-1, best)
    phase = phase / phase.abs().clamp_min(1e-9)
    prev, following = index - lag, index + lag
    left, right = prev >= 0, following < n
    earlier = iq.gather(-1, prev.clamp(0, n - 1)) * phase
    later = iq.gather(-1, following.clamp(0, n - 1)) * phase.conj()
    consensus = (earlier * left + later * right) / (left.int() + right.int()).clamp_min(1)
    innovation = coherence.gather(-1, best).square() * (consensus - iq)

    # Nonoverlapping frames from consecutive repetitions. Suppress the statistic
    # when the lag or the number of complete repetitions gives too little evidence.
    window = 128
    offsets = torch.arange(1, 9, 2, device=iq.device)
    positions = lag[:, :, None] * offsets[None, :, None] + index[None, None, :window]
    valid = (positions[..., -1] < n) & (lag >= window)
    indices = positions.clamp(max=n - 1).flatten(1)
    first = iq.gather(-1, (indices - lag).clamp_min(0)).unflatten(-1, (len(offsets), window))
    second = iq.gather(-1, indices).unflatten(-1, (len(offsets), window))
    a, b = [torch.fft.fft(z, norm="ortho") * valid[..., None] for z in (first, second)]
    cross_power = (a.conj() * b).sum(1).abs().square()
    total_power = a.abs().square().sum(1) * b.abs().square().sum(1)
    count = valid.sum(-1, keepdim=True)
    spectral = (cross_power.sum(-1, keepdim=True) /
                total_power.sum(-1, keepdim=True).clamp_min(1e-9)).clamp(max=1.)
    return innovation, spectral * (count >= 2), count.to(iq.real.dtype) / len(offsets)


def band_mean(spectrum):
    return spectrum.unflatten(-1, (BANDS, -1)).mean(-1)


def render_gain(q, basis, gain):
    edit = (basis.unflatten(-1, (BANDS, -1)) * gain[..., None]).flatten(-2)
    return q + torch.fft.ifft(edit, norm="ortho")


def gain_projection(basis, target, initial, precision=None, ridge=0.):
    """Exact bounded coordinate update for disjoint FFT bands and diagonal W."""
    weights = 1. if precision is None else precision
    energy = band_mean(basis.abs().square() * weights) / BANDS
    correlation = band_mean((basis.conj() * torch.fft.fft(target, norm="ortho")).real * weights) / BANDS
    return ((correlation + ridge * initial) / (energy + ridge).clamp_min(1e-10)).clamp(*GAIN_LIMITS)


class BoundedReceiveAction(Action):
    """DURA reflect-boundary FIR plus time-varying main and bounded conjugate response."""

    def __init__(self, kernel, main, image):
        image = image * (.25 / image.abs().clamp_min(.25))
        super().__init__(kernel, main, image)

    def apply(self, canonical):
        return self(canonical)


class Observation(NamedTuple):
    q: torch.Tensor
    basis: torch.Tensor
    gain: torch.Tensor
    signal: torch.Tensor
    action: BoundedReceiveAction
    precision: torch.Tensor


class StageReadout(NamedTuple):
    signal: torch.Tensor
    waveform: torch.Tensor
    prior: torch.Tensor
    action: BoundedReceiveAction
    gain: torch.Tensor
    projected: torch.Tensor


class SharedReceiveWaveform(nn.Module):
    """A single native-length IQ path shared by the two protocol adapters."""

    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"Unknown restore arm: {arm}")
        self.arm = arm
        self.direction = Core(incoming=6, widths=(16, 24, 36, 48))
        self.context = nn.Linear(48, 48)
        self.gain = nn.Sequential(nn.Conv1d(5, 24, 3, padding=1, padding_mode="circular"),
                                  nn.SiLU(), zero_head(nn.Conv1d(24, 1, 1)))
        self.estimator = PacketActionEstimator(widths=(16, 24, 36, 48))
        self.prior = Core(incoming=8, widths=(16, 24, 32, 40))
        self.refinement = nn.Sequential(nn.Conv1d(6, 16, 7, padding=3), nn.SiLU(),
                                        nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                                        zero_head(nn.Linear(16, 14)))

    def decompose(self, observed, *, coherence_enabled=True):
        repeat, coherence, count = repeat_context(observed)
        if not coherence_enabled:
            coherence, count = torch.zeros_like(coherence), torch.zeros_like(count)
        features = torch.cat((channels(observed), channels(repeat),
                              coherence[:, None].expand(-1, 1, observed.shape[-1]),
                              count[:, None].expand(-1, 1, observed.shape[-1])), 1)
        skips = self.direction.encoder(features)
        state = skips[-1]
        state = state + self.context(state.mean(-1)).unsqueeze(-1)
        for block, skip in zip(self.direction.decode, skips[-2::-1], strict=True):
            state = block(torch.cat((F.interpolate(state, size=skip.shape[-1], mode="linear",
                                                    align_corners=False), skip), 1))
        q = observed + unpack(self.direction.out(state))
        basis = torch.fft.fft(observed - q, norm="ortho")
        raw_spectrum = torch.fft.fft(observed, norm="ortho")
        q_spectrum = torch.fft.fft(q, norm="ortho")
        statistics = torch.stack((band_mean(raw_spectrum.abs().square()).log1p(),
                                  band_mean(q_spectrum.abs().square()).log1p(),
                                  band_mean(basis.abs().square()).log1p(),
                                  coherence.expand(-1, BANDS), count.expand(-1, BANDS)), 1)
        # Zero logits start at g=0. Negative gains can extrapolate beyond q.
        logits = self.gain(statistics).squeeze(1) + log(1.5)
        g0 = GAIN_LIMITS[0] + (GAIN_LIMITS[1] - GAIN_LIMITS[0]) * logits.sigmoid()
        return q, basis, g0

    def observation(self, observed, *, independent=False, coherence_enabled=True):
        q, basis, gain = self.decompose(observed, coherence_enabled=coherence_enabled)
        signal = render_gain(q, basis, gain)
        action, variance = self.estimator(channels(observed), channels(signal.detach() if independent else signal),
                                          action_factory=BoundedReceiveAction)
        # Learned packet confidence with a positive floor, modulated by spectral support.
        confidence = .125 / (.125 + variance[:, None])
        precision = confidence * observation_precision(signal, bands=16, contrast=.6)
        return Observation(q, basis, gain, signal, action, precision)

    def refine(self, action, signal, waveform, residual):
        features = torch.cat(tuple(channels(z) for z in (signal, waveform, residual)), 1)
        change = self.refinement(features).tanh()
        real, imag = change[:, :12].chunk(2, dim=1)
        delta = F.pad(.05 * torch.complex(real, imag), (0, action.length - real.shape[-1]))
        phase = torch.polar(1. + .05 * change[:, -2:-1], .125 * change[:, -1:])
        return BoundedReceiveAction(action.kernel + delta, action.main * phase, action.image)

    def prior_proposal(self, observed, signal, waveform, action, projected, precision):
        return waveform + unpack(self.prior(torch.cat(tuple(
            channels(z) for z in (observed, signal, waveform, action.adjoint(signal - projected))), 1)))

    def stages(self, observed, state):
        q, basis, g0, signal, action, precision = state
        gain, waveform = g0, signal
        results = []
        for step in range(2):
            projected = action.apply(waveform)
            if self.arm != "one_way":
                if step and self.arm == "refined":
                    action = self.refine(action, signal, waveform, signal - projected)
                    projected = action.apply(waveform)
                gain = gain_projection(basis, projected - q, g0, precision, RHO)
                signal = render_gain(q, basis, gain)
            prior = self.prior_proposal(observed, signal, waveform, action, projected, precision)
            waveform = proximal(prior, signal, action, SOLVE_STRENGTH, CG_STEPS, precision)
            results.append(StageReadout(signal, waveform, prior, action, gain, action.apply(waveform)))
        return tuple(results)

    def forward(self, iq):
        if iq.ndim != 2 or not iq.is_complex() or iq.shape[-1] not in (256, 8192):
            raise ValueError("Expected one or more current complex IQ packets of native length")
        scale = rms(iq)
        observed = iq / scale
        return self.stages(observed, self.observation(observed))[-1].waveform * scale
