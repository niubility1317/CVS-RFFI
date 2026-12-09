"""Native IQ-only source-supervised LoRa and WiSig restoration candidates."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .observation_gain import ReceiveAction
from .shared_iq_restorer import (
    ShortActionEstimator, TimedReceiveAction, TimingEstimator, channels, delay_wave, power, proximal,
    small_head, unpack,
)


METHODS = (
    "tcn_residual", "tcn_real_gain", "local_conformer", "fir_unroll",
    "fir_kalman", "fir_ssm", "fir_sparse_attention", "fir_state_diffusion", "diffusion", "flow",
)
SIDE_LENGTHS = {"lora": 8192, "wisig": 256}
STATE_WINDOW = {"lora": 64, "wisig": 16}
CAPTURE_DELAY = 24
WIDTH = 24
BRIDGE_STEPS = 4
RMS_FLOOR = 1e-6


def rms(value):
    return power(value).clamp_min(RMS_FLOOR ** 2).sqrt()


def bound(value, limit):
    return value * (limit / rms(value)).clamp(max=1.)


def relative_error(estimate, reference):
    return (power(estimate - reference) / power(reference).clamp_min(.01)).mean()


def features(value):
    previous = F.pad(value[:, :-1], (1, 0))
    relation = value * previous.conj() / (value.abs() * previous.abs()).clamp_min(.01)
    return torch.stack((value.real, value.imag, value.abs().log1p(), relation.real, relation.imag), dim=1)


def ddim(point, field):
    """Fixed four-step, eta-zero DDIM with the conditional residual-state mean as initializer."""
    for index in range(BRIDGE_STEPS):
        t = 1. - index / BRIDGE_STEPS
        time = point.real.new_full((len(point),), t)
        angle = t * math.pi / 2.
        next_angle = (t - 1. / BRIDGE_STEPS) * math.pi / 2.
        velocity = field(point, time)
        residual = math.cos(angle) * point - math.sin(angle) * velocity
        noise = math.sin(angle) * point + math.cos(angle) * velocity
        point = math.cos(next_angle) * residual + math.sin(next_angle) * noise
    return point


def diffusion_prediction(residual, field):
    """Cosine-schedule velocity prediction for either complex IQ or a real state."""
    time = torch.rand(len(residual), device=residual.device, dtype=residual.real.dtype)
    fraction = time.view((-1,) + (1,) * (residual.ndim - 1))
    # Include zero innovations to match the deterministic initializer used in DDIM.
    noise = .35 * torch.randn_like(residual) * (torch.rand_like(fraction) > .25)
    a = (math.pi / 2. * fraction).cos()
    b = (math.pi / 2. * fraction).sin()
    point = a * residual + b * noise
    velocity = field(point, time)
    target = a * noise - b * residual
    return a * point - b * velocity, (velocity - target).abs().square()


class TemporalBlock(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.local = nn.Conv1d(WIDTH, WIDTH, 7, dilation=dilation, padding=3 * dilation, groups=WIDTH)
        self.mix = nn.Conv1d(WIDTH, WIDTH, 1)

    def forward(self, samples):
        return samples + self.mix(F.silu(self.local(samples)))


class LocalConformer(nn.Module):
    """A compact convolution and sample-attention block with overlapping 64-sample windows."""

    def __init__(self):
        super().__init__()
        self.pre = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 2 * WIDTH), nn.SiLU(),
                                 nn.Linear(2 * WIDTH, WIDTH))
        self.norm = nn.LayerNorm(WIDTH)
        self.attention = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.local = TemporalBlock(1)
        self.post = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 2 * WIDTH), nn.SiLU(),
                                  nn.Linear(2 * WIDTH, WIDTH))
        relative = torch.arange(64).sub(torch.arange(64)[:, None]).abs()
        self.register_buffer("position_bias", -relative.float() / 32., persistent=False)

    def forward(self, samples):
        batch, width, length = samples.shape
        tokens = samples.transpose(1, 2)
        tokens = tokens + .5 * self.pre(tokens)
        # Keep the central half of each window so edits have context across output block boundaries.
        frames = F.pad(tokens.transpose(1, 2), (16, 16)).unfold(-1, 64, 32)
        frames = frames.permute(0, 2, 3, 1).reshape(-1, 64, width)
        normalized = self.norm(frames)
        frames = self.attention(normalized, normalized, normalized, attn_mask=self.position_bias,
                                need_weights=False)[0]
        tokens = tokens + frames[:, 16:48].reshape(batch, length, width)
        tokens = self.local(tokens.transpose(1, 2)).transpose(1, 2)
        return (tokens + .5 * self.post(tokens)).transpose(1, 2)


def affine_scan(decay, update):
    """Evaluate independent first-order recurrences on all windows by doubling."""
    stride = 1
    while stride < update.shape[1]:
        delayed_update = decay[:, stride:] * update[:, :-stride]
        update = torch.cat((update[:, :stride], update[:, stride:] + delayed_update), dim=1)
        decay = torch.cat((decay[:, :stride], decay[:, stride:] * decay[:, :-stride]), dim=1)
        stride *= 2
    return update


class KalmanPhase(nn.Module):
    """A scalar phase-nuisance state with steady-state Kalman gains and a two-sided estimate."""

    def __init__(self):
        super().__init__()
        self.measure = small_head(nn.Linear(WIDTH, 2))
        self.log_process = nn.Parameter(torch.tensor(-4.))

    def forward(self, tokens, variance):
        phase, log_noise = self.measure(tokens).tanh().unbind(-1)
        noise = (variance + .01) * (2. * log_noise).exp()
        process = self.log_process.clamp(-9., -1.).exp()
        gain = 2. * process / ((process.square() + 4. * process * noise).sqrt() + process)
        update = (gain * phase).unsqueeze(-1)
        decay = (1. - gain).unsqueeze(-1)
        first = affine_scan(decay, update)
        last = affine_scan(decay.flip((1,)), update.flip((1,))).flip((1,))
        smoothed = .5 * (first + last)
        return torch.cat((smoothed, torch.zeros_like(smoothed)), dim=-1)


class SelectiveState(nn.Module):
    """Small input-dependent state recurrence over windows in both directions."""

    def __init__(self):
        super().__init__()
        self.recurrent = nn.Linear(WIDTH, 16)
        self.read = small_head(nn.Linear(16, 2))

    def forward(self, tokens, variance):
        update, decay = self.recurrent(tokens).chunk(2, dim=-1)
        decay = .1 + .88 * (decay + 2. * variance.unsqueeze(-1)).sigmoid()
        update = (1. - decay) * update.tanh()
        first = affine_scan(decay, update)
        last = affine_scan(decay.flip((1,)), update.flip((1,))).flip((1,))
        return self.read(torch.cat((first, last), dim=-1)).tanh()


class SparseWindowState(nn.Module):
    """Cross-window evidence updates phase and precision states through four donor windows."""

    def __init__(self):
        super().__init__()
        self.query = nn.Linear(WIDTH, 8)
        self.key = nn.Linear(WIDTH, 8)
        self.evidence = nn.Linear(WIDTH, 4)
        self.reliability = nn.Linear(WIDTH, 1)
        self.read = small_head(nn.Linear(8, 2))

    def forward(self, tokens, variance):
        query = F.normalize(self.query(tokens), dim=-1, eps=1e-6)
        key = F.normalize(self.key(tokens), dim=-1, eps=1e-6)
        evidence = self.evidence(tokens).tanh()
        reliability = (self.reliability(tokens).squeeze(-1) - 4. * variance).sigmoid()
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        distance = (positions[:, None] - positions).abs()
        scores = query @ key.transpose(1, 2) - .08 * distance.log1p() + .35 * reliability[:, None, :]
        # Keep enough geometric separation that short-range evidence has its matched local control.
        scores = scores.masked_fill((distance <= 1) | (reliability[:, None, :] < .25), -1e4)
        score, index = scores.topk(min(4, tokens.shape[1]), dim=-1)
        valid = score > -.25
        weights = score.masked_fill(~valid, -1e4).softmax(-1) * valid
        batch = torch.arange(len(tokens), device=tokens.device)[:, None, None]
        donors = (evidence[batch, index] * weights.unsqueeze(-1)).sum(-2)
        consensus = torch.where(valid.any(dim=-1, keepdim=True), donors, evidence)
        return self.read(torch.cat((evidence, consensus), dim=-1)).tanh()


class DiffusedWindowState(nn.Module):
    """Conditional diffusion over only local receive phase and log precision."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(WIDTH + 4, WIDTH, 5, padding=2), nn.SiLU(),
                                 TemporalBlock(2), small_head(nn.Conv1d(WIDTH, 2, 1)))

    def field(self, point, time, tokens, variance):
        steps = tokens.shape[1]
        time = time[:, None, None].expand(-1, steps, -1)
        noise = variance[:, None, :].expand(-1, steps, -1)
        context = torch.cat((tokens, point, time, noise), dim=-1)
        return self.net(context.transpose(1, 2)).transpose(1, 2)

    def forward(self, tokens, variance):
        point = tokens.new_zeros((*tokens.shape[:2], 2))
        return ddim(point, lambda value, time: self.field(value, time, tokens, variance)).clamp(-1., 1.)

    def loss(self, target, weight, tokens, variance):
        _, error = diffusion_prediction(target, lambda value, time: self.field(value, time, tokens, variance))
        return (error * weight).sum() / weight.sum().clamp_min(1.)


class Input(NamedTuple):
    observed: torch.Tensor
    base: torch.Tensor
    encoding: torch.Tensor
    scale: torch.Tensor
    timing: object | None

    def restore_units(self, value):
        # Leave effectively silent acquisitions at their observed level.
        return torch.where(self.scale > RMS_FLOOR, value, self.observed) * self.scale


class Readout(NamedTuple):
    restored: torch.Tensor
    coarse: torch.Tensor
    action: object | None = None
    variance: torch.Tensor | None = None
    fir: object | None = None
    state_tokens: torch.Tensor | None = None


class Restorer(nn.Module):
    """Common sample stem with source-trained native capture and restoration operators."""

    def __init__(self, method):
        super().__init__()
        if method not in METHODS:
            raise ValueError(f"Unknown evidence restorer {method!r}")
        self.method = method
        self.timing = TimingEstimator(CAPTURE_DELAY, WIDTH)
        nn.init.constant_(self.timing.net[-1].bias, -2.5)
        self.stem = nn.Sequential(nn.Conv1d(5, WIDTH, 9, padding=4), nn.SiLU(), TemporalBlock(1),
                                  TemporalBlock(4))
        if not method.startswith("fir_"):
            self.prior = (LocalConformer() if method == "local_conformer"
                          else nn.Sequential(TemporalBlock(8), TemporalBlock(16)))
            self.residual = small_head(nn.Conv1d(WIDTH, 2, 1))
        if method == "tcn_real_gain":
            self.gain = nn.Sequential(nn.Linear(WIDTH, 8), nn.SiLU(), small_head(nn.Linear(8, 1)))
        if method.startswith("fir_"):
            self.fir = ShortActionEstimator(WIDTH, regularization=.1)
            self.variance = small_head(nn.Linear(WIDTH, 1))
            nn.init.constant_(self.variance.bias, -2.5)
            self.refine = nn.Sequential(nn.Conv1d(WIDTH + 2, WIDTH, 5, padding=2), nn.SiLU(),
                                        TemporalBlock(8), small_head(nn.Conv1d(WIDTH, 2, 1)))
            state = {"fir_kalman": KalmanPhase, "fir_ssm": SelectiveState, "fir_sparse_attention": SparseWindowState,
                     "fir_state_diffusion": DiffusedWindowState}
            self.state = state[method]() if method in state else None
        if method in ("diffusion", "flow"):
            self.field = nn.Sequential(nn.Conv1d(WIDTH + 5, WIDTH, 5, padding=2), nn.SiLU(),
                                       TemporalBlock(4), TemporalBlock(8), small_head(nn.Conv1d(WIDTH, 2, 1)))

    def _input(self, received, side):
        if side not in SIDE_LENGTHS or received.ndim != 2 or received.shape[-1] != SIDE_LENGTHS[side]:
            raise ValueError("Expected [batch, 8192] LoRa or [batch, 256] WiSig IQ")
        if not received.is_complex():
            raise TypeError("IQ must have complex dtype")
        scale = rms(received)
        observed = received / scale
        timing = self.timing(observed) if side == "wisig" else None
        base = timing.advance(observed) if timing is not None else observed
        return Input(observed, base, self.stem(features(base)), scale, timing)

    def _direct(self, packet):
        context = self.prior(packet.encoding)
        edit = bound(unpack(self.residual(context)), .35)
        coarse = packet.base + edit
        if self.method == "tcn_real_gain":
            # A positive packet dose preserves the entire complex direction of the coarse edit.
            gain = 1. + .5 * self.gain(context.mean(-1)).tanh()
            return Readout(packet.base + gain * edit, coarse)
        return Readout(coarse, coarse)

    def _physical(self, packet, side):
        variance = .001 + .75 * self.variance(packet.encoding.mean(-1)).sigmoid()
        weight = 1.5 / (1. + 12. * variance)
        # The raw lag and band summaries include short-range roughness against a bounded local mean.
        local_mean = F.avg_pool1d(channels(packet.base), 3, stride=1, padding=1, count_include_pad=False)
        fir = self.fir(packet.base, unpack(local_mean))
        precision = None
        action = fir
        tokens = None
        if self.state is not None:
            window = STATE_WINDOW[side]
            tokens = F.avg_pool1d(packet.encoding, window, stride=window).transpose(1, 2)
            state = self.state(tokens, variance)
            state = F.interpolate(state.transpose(1, 2), size=packet.base.shape[-1], mode="linear",
                                  align_corners=False)
            phase, log_precision = state.unbind(1)
            phase = .35 * (phase - phase.mean(-1, keepdim=True))
            action = ReceiveAction(fir, torch.polar(torch.ones_like(phase), phase))
            precision_values = (.7 * log_precision).exp()
            if packet.timing is not None:
                precision_values = packet.timing.apply(precision_values)
            precision = lambda value: value * precision_values
        if packet.timing is not None:
            # Timing's transpose never treats the reflected output-tail initializer as a measurement.
            action = TimedReceiveAction(action, packet.timing)
        coarse = proximal(packet.base, packet.observed, action, weight, 2, precision)
        local = torch.cat((packet.encoding, channels(coarse - packet.base)), dim=1)
        prior = coarse + bound(unpack(self.refine(local)), .15)
        restored = proximal(prior, packet.observed, action, .6 * weight, 2, precision)
        return Readout(restored, coarse, action, variance, fir, tokens)

    def _state_loss(self, packet, readout, reference, signal, side):
        window = STATE_WINDOW[side]
        with torch.no_grad():
            nominal = readout.fir.apply(reference)
            noise = packet.observed - signal
            valid = torch.ones_like(reference.real)
            if packet.timing is not None:
                signal = packet.timing.advance(signal)
                noise = packet.timing.advance(noise)
                valid[:, -CAPTURE_DELAY:] -= packet.timing.gate
            valid_count = valid.unflatten(-1, (-1, window)).sum(-1)

            def local_mean(values):
                return (values * valid).unflatten(-1, (-1, window)).sum(-1) / valid_count.clamp_min(1.)

            cross = local_mean(nominal.conj() * signal)
            level = local_mean(nominal.abs().square()) * local_mean(signal.abs().square())
            coherence = (cross.abs() / level.clamp_min(1e-8).sqrt()).clamp(max=1.)
            phase = (cross * cross.sum(-1, keepdim=True).conj()).angle()
            phase = (phase / .35).clamp(-1., 1.)
            noise_power = local_mean(noise.abs().square()).clamp_min(1e-4)
            packet_power = (noise.abs().square() * valid).sum(-1, keepdim=True) / valid.sum(-1, keepdim=True)
            precision = ((packet_power.clamp_min(1e-4).log() - noise_power.log()) / .7).clamp(-1., 1.)
            target = torch.stack((phase, precision), dim=-1)
            weight = torch.stack((coherence.square(), torch.ones_like(coherence)), dim=-1)
            weight = weight * (valid_count.unsqueeze(-1) / window)
        return self.state.loss(target, weight, readout.state_tokens, readout.variance)

    def _field(self, condition, point, time):
        time = time[:, None, None].expand(-1, 1, point.shape[-1])
        return unpack(self.field(torch.cat((condition, channels(point), time), dim=1)))

    def _bridge(self, packet, anchor):
        condition = torch.cat((packet.encoding, channels(anchor - packet.base)), dim=1)
        point = torch.zeros_like(anchor)
        if self.method == "flow":
            for index in range(BRIDGE_STEPS):
                time = point.real.new_full((len(point),), index / BRIDGE_STEPS)
                point = point + self._field(condition, point, time) / BRIDGE_STEPS
        else:
            point = ddim(point, lambda value, time: self._field(condition, value, time))
        return anchor + bound(point, .30)

    def _bridge_loss(self, packet, anchor, reference):
        condition = torch.cat((packet.encoding, channels(anchor - packet.base)), dim=1)
        residual = reference - anchor
        if self.method == "flow":
            time = torch.rand(len(reference), device=reference.device, dtype=reference.real.dtype)
            fraction = time[:, None]
            point = fraction * residual
            velocity = self._field(condition, point, time)
            estimate = point + (1. - fraction) * velocity
            error = (velocity - residual).abs().square()
        else:
            estimate, error = diffusion_prediction(residual, lambda value, time: self._field(condition, value, time))
        return anchor + bound(estimate, .30), error.mean()

    def _readout(self, packet, side):
        if self.method.startswith("fir_"):
            return self._physical(packet, side)
        return self._direct(packet)

    def forward(self, received, side):
        packet = self._input(received, side)
        readout = self._readout(packet, side)
        restored = (self._bridge(packet, readout.coarse) if self.method in ("diffusion", "flow")
                    else readout.restored)
        return packet.restore_units(restored)

    def forward_controls(self, received, side):
        """Matched fixed 1.5× and undosed controls for the exact same learned TCN edit."""
        if self.method not in ("tcn_residual", "tcn_real_gain"):
            raise ValueError("The fixed-dose control is defined for the TCN proposals")
        packet = self._input(received, side)
        coarse = self._direct(packet).coarse
        fixed = packet.base + 1.5 * (coarse - packet.base)
        return {"coarse": packet.restore_units(coarse), "fixed_gain": packet.restore_units(fixed)}

    def loss(self, received, clean, noiseless, side):
        """Source pairs supervise canonical IQ, plus receive action and variance for FIR methods."""
        packet = self._input(received, side)
        reference = clean / packet.scale
        signal = noiseless / packet.scale
        auxiliary = reference.real.new_zeros(())
        readout = self._readout(packet, side)
        if self.method in ("flow", "diffusion"):
            restored, bridge_error = self._bridge_loss(packet, readout.coarse, reference)
            auxiliary = .35 * bridge_error + .25 * relative_error(readout.coarse, reference)
        else:
            restored = readout.restored
            if self.method == "tcn_real_gain":
                auxiliary = .25 * relative_error(readout.coarse, reference)
            if readout.action is not None:
                variance = power(packet.observed - signal).detach().clamp_min(1e-4)
                calibration = F.smooth_l1_loss(readout.variance.log(), variance.log())
                auxiliary = (.2 * relative_error(readout.action.apply(reference), signal)
                             + .05 * calibration + .15 * relative_error(readout.coarse, reference))
                if self.method == "fir_state_diffusion":
                    auxiliary = auxiliary + .1 * self._state_loss(packet, readout, reference, signal, side)
        if packet.timing is not None:
            # Derive packet-origin supervision exclusively from source clean/signal pairs.
            with torch.no_grad():
                ref = reference[:, :-CAPTURE_DELAY]
                shifted = delay_wave(signal, -CAPTURE_DELAY)[:, :-CAPTURE_DELAY]
                fixed = signal[:, :-CAPTURE_DELAY]
                fixed_fit = (ref.conj() * fixed).mean(-1, keepdim=True).abs() / (rms(ref) * rms(fixed))
                shifted_fit = (ref.conj() * shifted).mean(-1, keepdim=True).abs() / (rms(ref) * rms(shifted))
                difference = shifted_fit - fixed_fit
                timing_weight = (difference.abs() / .15).clamp(max=1.)
                delayed = (difference > 0.).to(reference.real.dtype)
            timing_error = F.binary_cross_entropy_with_logits(packet.timing.logit, delayed, reduction="none")
            auxiliary = auxiliary + .25 * (timing_error * timing_weight).mean()
        return (relative_error(restored, reference)
                + .05 * relative_error(restored.diff(), reference.diff()) + auxiliary)
