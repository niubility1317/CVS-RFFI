"""Native-grid IQ restoration with a joint temporal and positive spectral proposal."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


ARMS = ("residual", "physical", "coupled")


def power(iq):
    return iq.abs().square().mean(dim=-1, keepdim=True)


def constrain_edit(received, proposal, max_rms):
    delta = proposal - received
    factor = max_rms * (power(received) / power(delta).clamp_min(1e-12)).sqrt()
    return received + factor.clamp(max=1.) * delta


def periodic_innovation(received, peaks=1):
    """Estimate a complex aligned repeat direction from the current packet alone."""
    size = received.shape[-1]
    lags = torch.arange(min(8, size // 2), size // 2 + 1, device=received.device)
    spectrum = torch.fft.fft(received, n=2 * size)
    correlation = torch.fft.ifft(spectrum.abs().square())[:, lags]
    energy = torch.nn.functional.pad(received.abs().square().cumsum(-1), (1, 0))
    overlap_energy = energy[:, size - lags] * (energy[:, -1:] - energy[:, lags])
    coherence = (correlation.abs() / overlap_energy.clamp_min(1e-12).sqrt()).clamp(max=1.)
    if peaks > 1:
        # Combine distinct correlation peaks using the evidence from their valid overlaps.
        local_peak = coherence == F.max_pool1d(coherence.unsqueeze(1), 5, stride=1, padding=2).squeeze(1)
        score, selected = (coherence * local_peak).topk(min(peaks, len(lags)), dim=-1)
        delay = lags[selected].unsqueeze(-1)
        cross = correlation.gather(1, selected)
        phase = (cross / cross.abs().clamp_min(1e-12)).unsqueeze(-1)
        time = torch.arange(size, device=received.device)
        left, right = time - delay, time + delay
        valid_left, valid_right = left >= 0, right < size
        samples = received[:, None, :].expand(-1, delay.shape[1], -1)
        left_wave = samples.gather(-1, left.clamp(0, size - 1)) * phase * valid_left
        right_wave = samples.gather(-1, right.clamp(0, size - 1)) * phase.conj() * valid_right
        weight = score.square().unsqueeze(-1)
        overlap = (weight * (valid_left.int() + valid_right.int())).sum(1)
        consensus = (weight * (left_wave + right_wave)).sum(1) / overlap.clamp_min(1e-12)
        innovation = torch.where(overlap > 1e-12, consensus - received, 0.)
        return score[:, :1].square() * innovation

    peak = coherence.argmax(-1, keepdim=True)
    lag = lags[peak]
    phase = correlation.gather(1, peak)
    phase = phase / phase.abs().clamp_min(1e-12)
    t = torch.arange(size, device=received.device).unsqueeze(0)
    left, right = t - lag, t + lag
    valid_left, valid_right = left >= 0, right < size
    aligned = (received.gather(1, left.clamp(0, size - 1)) * phase * valid_left
               + received.gather(1, right.clamp(0, size - 1)) * phase.conj() * valid_right)
    consensus = aligned / (valid_left.int() + valid_right.int()).clamp_min(1)
    return coherence.gather(1, peak).square() * (consensus - received)


def channels(iq):
    return torch.stack((iq.real, iq.imag), dim=1)


def unpack(iq):
    return torch.complex(iq[:, 0], iq[:, 1])


def small_head(layer):
    nn.init.normal_(layer.weight, std=1e-3)
    nn.init.zeros_(layer.bias)
    return layer


class TemporalResidual(nn.Module):
    def __init__(self, inputs, width, context_dilation=None):
        super().__init__()
        context = () if context_dilation is None else (
            nn.Conv1d(width, width, 3, dilation=context_dilation, padding=context_dilation), nn.SiLU(),
        )
        self.net = nn.Sequential(
            nn.Conv1d(inputs, width, 5, padding=2), nn.SiLU(),
            nn.Conv1d(width, width, 5, dilation=3, padding=6), nn.SiLU(),
            *context,
            small_head(nn.Conv1d(width, 2, 3, padding=1)),
        )

    def forward(self, *iq):
        return unpack(self.net(torch.cat(tuple(map(channels, iq)), dim=1)).tanh())


class LocalSpectralPrior(nn.Module):
    """Propose a time-domain residual from two overlapping spectra of the same packet."""

    def __init__(self, width, windows):
        super().__init__()
        if len(windows) != 2 or windows[0] >= windows[1] or any(n < 4 or n % 2 for n in windows):
            raise ValueError("Expected two increasing even spectral windows")
        self.windows = tuple(windows)
        for size in self.windows:
            self.register_buffer(f"window_{size}", torch.hann_window(size).sqrt(), persistent=False)
        self.net = nn.Sequential(
            nn.Conv2d(7, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=(1, 2), dilation=(1, 2)), nn.SiLU(),
            small_head(nn.Conv2d(width, 4, 3, padding=1)),
        )

    def propose(self, iq, window):
        size, length = len(window), iq.shape[-1]
        hop = size // 2
        padded = F.pad(iq, (hop, hop + (-length % hop)))
        spectra = torch.fft.fft(padded.unfold(-1, size, hop) * window, norm="ortho")
        anchor, current, innovation = spectra.unbind(0)
        mag = spectra.abs()
        relative = spectra / (1. + mag)
        anchor_relative, current_relative, innovation_relative = relative.unbind(0)
        a = anchor_relative * current_relative.conj()
        e = innovation_relative * current_relative.conj()
        features = torch.stack((*mag.log1p().unbind(0), a.real, a.imag, e.real, e.imag), dim=1)
        current_real, current_imag, residual_real, residual_imag = self.net(features).tanh().unbind(1)
        correction = (current * torch.complex(current_real, current_imag)
                      + innovation * torch.complex(residual_real, residual_imag))
        frames = torch.fft.ifft(correction, norm="ortho") * window
        # With square-root Hann and half-window overlap, each retained sample has unit weight.
        return (frames[:, :-1, hop:] + frames[:, 1:, :hop]).flatten(1)[..., :length]

    def forward(self, anchor, current, innovation):
        iq = torch.stack((anchor, current, innovation))
        first, second = (self.propose(iq, getattr(self, f"window_{size}")) for size in self.windows)
        proposal = .5 * (first + second)
        return proposal / power(proposal).clamp_min(1.).sqrt()


class RealGain(nn.Module):
    def __init__(self, width, log_limit):
        super().__init__()
        self.log_limit = log_limit
        self.net = nn.Sequential(
            nn.Conv1d(2, width, 5, padding=2, padding_mode="circular"), nn.SiLU(),
            small_head(nn.Conv1d(width, 1, 5, padding=2, padding_mode="circular")),
        )

    def forward(self, current, innovation):
        spectrum = torch.fft.fft(current, norm="ortho")
        residual = torch.fft.fft(innovation, norm="ortho")
        features = torch.stack((spectrum.abs().log1p(), residual.abs().log1p()), dim=1)
        log_gain = self.log_limit * self.net(features).squeeze(1).tanh()
        return torch.fft.ifft(log_gain.expm1() * spectrum, norm="ortho")


class PhaseProposal(nn.Module):
    """Propose a bounded rotation in the configured common coordinate system."""

    def __init__(self, width, bands, limit, domain="frequency"):
        super().__init__()
        if domain not in ("time", "frequency"):
            raise ValueError("Expected time- or frequency-domain phase proposals")
        self.domain = domain
        self.bands = bands
        self.limit = limit
        padding_mode = "zeros" if domain == "time" else "circular"
        dilation = 8 if domain == "time" else 1
        self.net = nn.Sequential(
            nn.Conv1d(6, width, 5, padding=2, padding_mode=padding_mode), nn.SiLU(),
            nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation, padding_mode=padding_mode), nn.SiLU(),
            small_head(nn.Conv1d(width, 1, 3, padding=1, padding_mode=padding_mode)),
        )

    def forward(self, current, innovation, damage, *, return_rotation=False):
        x, e = current, innovation
        if self.domain == "frequency":
            x, e = (torch.fft.fft(z, norm="ortho") for z in (current, innovation))
        amp, residual_amp = x.abs(), e.abs()
        orientation = x / (1 + amp)
        relation = (e * x.conj()) / (1 + amp * residual_amp)
        features = torch.stack((amp.log1p(), residual_amp.log1p(), orientation.real, orientation.imag,
                                relation.real, relation.imag), dim=1)
        if self.domain == "frequency":
            band = F.adaptive_avg_pool1d(torch.fft.fftshift(features, dim=-1), self.bands)
            interpolated = F.interpolate(self.net(band), size=current.shape[-1], mode="linear", align_corners=False)
            logits = torch.fft.ifftshift(interpolated[:, 0], dim=-1)
        else:
            logits = self.net(features)[:, 0]
        angle = self.limit * damage * logits.tanh()
        rotation = torch.polar(torch.ones_like(angle), angle)
        if return_rotation:
            return rotation
        rotated = rotation * x
        return torch.fft.ifft(rotated, norm="ortho") if self.domain == "frequency" else rotated


class DamageEstimator(nn.Module):
    """Estimate phase-invariant waveform damage from current IQ alone."""

    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(27, width), nn.SiLU(), small_head(nn.Linear(width, 1)))
        nn.init.constant_(self.net[-1].bias, -2.)

    def forward(self, received):
        lag = [(received * received.roll(k, -1).conj()).mean(-1) for k in (1, 2, 4, 8)]
        image = received.square().mean(-1)
        envelope = received.abs()
        time_energy = F.adaptive_avg_pool1d(envelope.square().unsqueeze(1), 8)[:, 0].log1p()
        spectrum = torch.fft.fftshift(torch.fft.fft(received, norm="ortho"), dim=-1)
        spectral_energy = F.adaptive_avg_pool1d(spectrum.abs().square().unsqueeze(1), 8)[:, 0].log1p()
        correlation = torch.stack((*(v for z in (*lag, image) for v in (z.real, z.imag)),
                                   envelope.mean(-1)), dim=1)
        return self.net(torch.cat((correlation, time_energy, spectral_energy), dim=1)).sigmoid()


class ReceiveAction(NamedTuple):
    direct: torch.Tensor
    early: torch.Tensor
    late: torch.Tensor
    image: torch.Tensor

    def apply(self, x):
        return (self.direct * x + self.early * x.roll(-1, -1)
                + self.late * x.roll(1, -1) + self.image * x.conj())

    def adjoint(self, x):
        # Adjoint uses the real inner product, including the conjugate-linear image.
        return (self.direct.conj() * x + self.early.conj() * x.roll(1, -1)
                + self.late.conj() * x.roll(-1, -1) + self.image * x.conj())


class ActionEstimator(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(7, width), nn.SiLU(), small_head(nn.Linear(width, 8)))

    def forward(self, received, coarse):
        lag = (received * received.roll(1, -1).conj()).mean(-1)
        image = received.square().mean(-1)
        shape = torch.stack((lag.real, lag.imag, image.real, image.imag,
                             received.abs().mean(-1), power(coarse - received)[:, 0],
                             power(coarse)[:, 0]), dim=1)
        tap = .35 * self.net(shape).tanh()
        direct, early, late, mirror = torch.complex(tap[:, :4], tap[:, 4:]).split(1, dim=1)
        return ReceiveAction(1 + direct, early, late, mirror)


class ShortReceiveAction(NamedTuple):
    response: torch.Tensor
    padding: int
    regularization: float

    def filter(self, x, response):
        length = x.shape[-1]
        padded = F.pad(x, (self.padding, self.response.shape[-1] - length - self.padding))
        filtered = torch.fft.ifft(torch.fft.fft(padded) * response)
        return filtered[..., self.padding:self.padding + length]

    def apply(self, x):
        return self.filter(x, self.response)

    def adjoint(self, x):
        return self.filter(x, self.response.conj())

    def inverse(self, x):
        response = (1. + self.regularization) * self.response.conj() / (
            self.response.abs().square() + self.regularization)
        return self.filter(x, response)


class ShortActionEstimator(nn.Module):
    """Estimate a centered stationary channel from the current packet."""

    def __init__(self, width, regularization, tap_limit=.18, half_width=3):
        super().__init__()
        if not 0. < regularization <= 1.:
            raise ValueError("The inverse requires a positive bounded ridge")
        self.regularization = regularization
        self.tap_limit = tap_limit
        self.half_width = half_width
        self.net = nn.Sequential(nn.Linear(16, width), nn.SiLU(),
                                 small_head(nn.Linear(width, 2 * (2 * half_width + 1))))

    def forward(self, received, coarse, feature_offset=None):
        lags = torch.stack([(received[:, k:] * received[:, :-k].conj()).sum(-1) / received.shape[-1]
                            for k in (1, 2, 3)], dim=1)
        spectrum = torch.fft.fftshift(torch.fft.fft(received, norm="ortho"), dim=-1)
        bands = F.adaptive_avg_pool1d(spectrum.abs().square().unsqueeze(1), 8)[:, 0].log1p()
        features = torch.cat((lags.real, lags.imag, bands, power(received - coarse), power(coarse)), dim=1)
        if feature_offset is not None:
            features = features + feature_offset
        real, imag = self.net(features).tanh().chunk(2, dim=1)
        center = torch.arange(-self.half_width, self.half_width + 1, device=received.device)
        impulse = torch.complex(real, imag) * self.tap_limit
        if self.half_width > 3:
            # Expanding the delay support should not multiply the allowed tail energy.
            tail_scale = (7. / (2 * self.half_width - 6)) ** .5
            impulse = impulse * torch.where(center.abs() <= 3, 1., tail_scale)
        impulse = impulse + (center == 0)
        padding = max(12, self.half_width)
        nfft = 1 << (received.shape[-1] + 2 * padding - 1).bit_length()
        taps = impulse.new_zeros((len(impulse), nfft)).scatter(-1, center.remainder(nfft).expand_as(impulse), impulse)
        return ShortReceiveAction(torch.fft.fft(taps), padding, self.regularization)


def reflected_indices(indices, size):
    """Fold integer coordinates at the observed boundaries."""
    edge = max(size - 1, 1)
    wrapped = indices.remainder(2 * edge)
    return (edge - (wrapped - edge).abs()).clamp(max=size - 1)


def delay_wave(iq, lag):
    positions = torch.arange(iq.shape[-1], device=iq.device) - lag
    return iq[..., reflected_indices(positions, iq.shape[-1])]


class PacketTiming(NamedTuple):
    logit: torch.Tensor
    gate: torch.Tensor
    lag: int

    def advance(self, observed):
        return observed + self.gate * (delay_wave(observed, -self.lag) - observed)

    def apply(self, canonical):
        return canonical + self.gate * (delay_wave(canonical, self.lag) - canonical)

    def adjoint(self, observed):
        size = observed.shape[-1]
        indices = reflected_indices(torch.arange(size, device=observed.device) - self.lag, size)
        delayed = torch.zeros_like(observed).scatter_add(-1, indices.expand_as(observed), observed)
        return observed + self.gate * (delayed - observed)


class ContinuousPacketTiming(NamedTuple):
    """One per-packet interpolated sample delay and its exact transpose."""
    logit: torch.Tensor
    gate: torch.Tensor
    lag: int

    def coordinates(self, size, device, sign):
        position = torch.arange(size, device=device)[None, :] + sign * self.gate * self.lag
        lower = position.floor()
        fraction = position - lower
        return (reflected_indices(lower.long(), size),
                reflected_indices(lower.long() + 1, size), fraction)

    def shift(self, value, sign):
        first, second, fraction = self.coordinates(value.shape[-1], value.device, sign)
        return value.gather(-1, first) * (1. - fraction) + value.gather(-1, second) * fraction

    def advance(self, observed):
        return self.shift(observed, 1.)

    def apply(self, canonical):
        return self.shift(canonical, -1.)

    def adjoint(self, observed):
        first, second, fraction = self.coordinates(observed.shape[-1], observed.device, -1.)
        result = torch.zeros_like(observed)
        result.scatter_add_(-1, first, observed * (1. - fraction))
        result.scatter_add_(-1, second, observed * fraction)
        return result


class SpectralPacketTiming(NamedTuple):
    """Reflect-extended fractional delay with phase-only spectrum and exact transpose."""
    logit: torch.Tensor
    gate: torch.Tensor
    lag: int

    def indices(self, size, device):
        return reflected_indices(torch.arange(-self.lag, size + self.lag, device=device), size)

    def transform(self, extended, sign):
        frequency = torch.fft.fftfreq(extended.shape[-1], device=extended.device)[None, :]
        angle = sign * 2. * torch.pi * frequency * self.gate * self.lag
        phase = torch.polar(torch.ones_like(angle), angle)
        return torch.fft.ifft(torch.fft.fft(extended, dim=-1) * phase, dim=-1)

    def shift(self, value, sign):
        size = value.shape[-1]
        extended = value[..., self.indices(size, value.device)]
        return self.transform(extended, sign)[..., self.lag:self.lag + size]

    def advance(self, observed):
        return self.shift(observed, 1.)

    def apply(self, canonical):
        return self.shift(canonical, -1.)

    def adjoint(self, observed):
        size = observed.shape[-1]
        padded = F.pad(observed, (self.lag, self.lag))
        extended = self.transform(padded, 1.)
        index = self.indices(size, observed.device).expand_as(extended)
        return torch.zeros_like(observed).scatter_add(-1, index, extended)


class TimingEstimator(nn.Module):
    def __init__(self, delay, width, timing_only_supervision=False, continuous=False, spectral=False):
        super().__init__()
        self.delay = delay
        self.timing_only_supervision = timing_only_supervision
        self.continuous = continuous
        self.spectral = spectral
        self.net = nn.Sequential(nn.Linear(12, width), nn.SiLU(), small_head(nn.Linear(width, 1)))
        nn.init.constant_(self.net[-1].bias, -7. if (continuous or spectral) else -1.2)

    def forward(self, received):
        size = received.shape[-1]
        lag = min(self.delay, size // 2)
        center = torch.tensor([1., .5, .75, 1.25, 1.5, 2.], device=received.device)
        center = (lag * center).round().long().unsqueeze(1)
        offsets = torch.arange(1, max(lag // 2, 1) + 1, device=received.device)

        def coherence(iq):
            left = iq[:, reflected_indices(center - offsets, size)]
            right = iq[:, reflected_indices(center + offsets, size)]
            dot = (left.conj() * right).mean(-1).abs()
            return dot / (power(left).squeeze(-1) * power(right).squeeze(-1)).clamp_min(1e-12).sqrt()

        t = torch.arange(size, device=received.device)
        detail = (received[:, reflected_indices(t - 1, size)] - 2. * received
                  + received[:, reflected_indices(t + 1, size)])
        logit = self.net(torch.cat((coherence(received), coherence(detail)), dim=1))
        if self.spectral:
            return SpectralPacketTiming(logit, logit.sigmoid(), lag)
        if self.continuous:
            return ContinuousPacketTiming(logit, logit.sigmoid(), lag)
        # Evaluate one physical operator in both training and deployment.
        gate = (logit >= 0).to(logit.dtype)
        if not self.timing_only_supervision:
            confidence = logit.sigmoid()
            gate = gate + (confidence - confidence.detach())
        return PacketTiming(logit, gate, lag)


class TimedReceiveAction(NamedTuple):
    channel: "ReceiveAction | ModulatedAction | ShortReceiveAction"
    timing: PacketTiming

    def apply(self, canonical):
        return self.timing.apply(self.channel.apply(canonical))

    def adjoint(self, observed):
        return self.channel.adjoint(self.timing.adjoint(observed))


class PhaseReceiveAction(NamedTuple):
    """Express the receive operator in the phase-corrected latent coordinates."""

    channel: ReceiveAction | ModulatedAction | ShortReceiveAction | TimedReceiveAction
    rotation: torch.Tensor

    def apply(self, canonical):
        return self.channel.apply(canonical * self.rotation.conj())

    def adjoint(self, observed):
        return self.rotation * self.channel.adjoint(observed)


ACTION_LAGS = (-1, 1, -2, 2, -4, 4, -8, 8)


class ModulatedAction(NamedTuple):
    direct: torch.Tensor
    echoes: torch.Tensor
    image: torch.Tensor
    envelope: torch.Tensor

    def apply(self, x):
        filtered = self.direct * x
        for lag, coefficient in zip(ACTION_LAGS, self.echoes.split(1, dim=1), strict=True):
            filtered = filtered + coefficient * x.roll(lag, -1)
        return self.envelope * filtered + self.image * x.conj()

    def adjoint(self, z):
        weighted = self.envelope.conj() * z
        filtered = self.direct.conj() * weighted
        for lag, coefficient in zip(ACTION_LAGS, self.echoes.split(1, dim=1), strict=True):
            filtered = filtered + coefficient.conj() * weighted.roll(-lag, -1)
        return filtered + self.image * z.conj()


class ModulatedActionEstimator(nn.Module):
    def __init__(self, width, knots):
        super().__init__()
        self.knots = knots
        count = len(ACTION_LAGS) + 2
        self.stationary = nn.Sequential(nn.Linear(14, width), nn.SiLU(), small_head(nn.Linear(width, 2 * count)))
        self.local = nn.Sequential(nn.Linear(14, width), nn.SiLU(), small_head(nn.Linear(width, 2)))

    def forward(self, received, coarse):
        lagged = [received * received.roll(k, -1).conj() for k in (1, 2, 4, 8)]
        image = received.square()
        features = torch.stack(
            (*(c for v in (*lagged, image) for c in (v.real, v.imag)),
             received.abs(), received.abs().square(), (coarse - received).abs().square(), coarse.abs().square()),
            dim=1,
        )
        average = features.mean(dim=-1)
        r, i = (.35 * self.stationary(average).tanh()).chunk(2, dim=1)
        coefficients = torch.complex(r, i)
        knots = F.adaptive_avg_pool1d(features, self.knots).transpose(1, 2)
        local = self.local(knots - average.unsqueeze(1)).tanh().transpose(1, 2)
        log_amp = .30 * local[:, :1]
        phase = (torch.pi / 2) * local[:, 1:].cumsum(dim=-1)
        # Fix the global phase gauge here; the stationary coefficients carry the constant phase.
        phase = phase - phase.mean(dim=-1, keepdim=True)
        amplitude_phase = F.interpolate(torch.cat((log_amp, phase), dim=1), size=received.shape[-1],
                                        mode="linear", align_corners=False)
        log_amp, phase = amplitude_phase.unbind(dim=1)
        return ModulatedAction(1 + coefficients[:, :1], coefficients[:, 1:-1], coefficients[:, -1:],
                               torch.polar(log_amp.exp(), phase))


def observation_precision(received, bands, contrast):
    """Give stronger weight to observable spectral energy at fixed mean precision."""
    strength = torch.fft.fft(received, norm="ortho").abs().square()
    pool = F.adaptive_avg_pool1d(strength.unsqueeze(1), bands)
    floor = pool.kthvalue(max(1, bands // 4), dim=-1, keepdim=True).values
    confidence = (1. - floor / pool.clamp_min(1e-12)).clamp(0., 1.)
    native = F.interpolate(confidence, size=received.shape[-1], mode="nearest").squeeze(1)
    return 1. + contrast * (native - native.mean(dim=-1, keepdim=True))


def apply_precision(x, precision):
    if precision is None:
        return x
    if callable(precision):
        return precision(x)
    spectrum = torch.fft.fft(x, norm="ortho")
    return torch.fft.ifft(spectrum * precision, norm="ortho")


def solve_receive_increment(rhs, action, weight, steps, precision=None, *, diagonal=None):
    """Solve the real normal equation with optional extra nonnegative diagonal curvature."""
    r = rhs
    direction, delta = r, torch.zeros_like(r)
    rr = power(r)
    for _ in range(steps):
        hd = direction + weight * action.adjoint(apply_precision(action.apply(direction), precision))
        if diagonal is not None:
            hd = hd + diagonal * direction
        alpha = rr / (direction.conj() * hd).real.mean(-1, keepdim=True).clamp_min(1e-14)
        delta = delta + alpha * direction
        r = r - alpha * hd
        next_rr = power(r)
        direction = r + (next_rr / rr.clamp_min(1e-14)) * direction
        rr = next_rr
    return delta


def proximal(proposal, received, action, weight, steps, precision=None, *, observation_residual=None):
    """Solve for a correction to the joint proposal under the same receive residual."""
    if observation_residual is None:
        observation_residual = received - action.apply(proposal)
    rhs = weight * action.adjoint(apply_precision(observation_residual, precision))
    return proposal + solve_receive_increment(rhs, action, weight, steps, precision)


class StageReadout(NamedTuple):
    before_solve: torch.Tensor
    restored: torch.Tensor
    spectral: torch.Tensor | None
    solved_retained: torch.Tensor | None
    retained: torch.Tensor | None
    phase_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    phase_transport: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None


class Restoration(NamedTuple):
    restored: torch.Tensor
    coarse: torch.Tensor
    stages: tuple[StageReadout, ...]
    scale: torch.Tensor
    received: torch.Tensor
    action: ReceiveAction | ModulatedAction | ShortReceiveAction | TimedReceiveAction | PhaseReceiveAction | None
    timing: PacketTiming | None
    damage: torch.Tensor | None
    edit_limit: float | torch.Tensor | None


class SharedIQRestorer(nn.Module):
    """Accept complex [B,T] or real [B,2,T], returning the same representation."""

    def __init__(self, recipe, arm="coupled"):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"Unknown restoration arm {arm}")
        self.arm = arm
        self.settings = dict(recipe)
        width = recipe["width"]
        repair = recipe.get("repair")
        self.coarse = TemporalResidual(2, width)
        local_prior = recipe.get("local_spectral_prior")
        self.temporal = nn.ModuleList(
            TemporalResidual(6, width, recipe.get("context_dilation")) if local_prior is None
            else LocalSpectralPrior(**local_prior) for _ in range(recipe["stages"])
        )
        self.timing = (TimingEstimator(recipe["timing_delay"], width, recipe.get("timing_only_supervision", False))
                       if "timing_delay" in recipe else None)
        self.action = None
        if arm != "residual":
            if "action_knots" in recipe:
                self.action = ModulatedActionEstimator(width, recipe["action_knots"])
            elif "stationary_inverse" in recipe:
                self.action = ShortActionEstimator(width, **recipe["stationary_inverse"])
            else:
                self.action = ActionEstimator(width)
        self.spectral = nn.ModuleList(RealGain(recipe["spectral_width"], recipe["log_gain_limit"])
                                      for _ in self.temporal) if arm == "coupled" else None
        self.phase_domain = repair.get("phase_domain", "frequency") if repair is not None else None
        self.rotate_receiver_frame = bool(repair and repair.get("rotate_receiver_frame"))
        if self.rotate_receiver_frame and self.phase_domain != "time":
            raise ValueError("The receive frame requires time-domain phase proposals")
        self.phase = (nn.ModuleList(PhaseProposal(recipe["spectral_width"], repair["phase_bands"], repair["phase_limit"],
                                                 domain=self.phase_domain)
                                    for _ in self.temporal) if repair is not None and arm == "coupled" else None)
        self.damage = DamageEstimator(width) if repair is not None else None

    def restore(self, iq, *, omit=None, transport=False, supervise_phase=False):
        """Run on complex IQ and retain stage readouts for frozen attribution."""
        cfg = self.settings
        scale = power(iq).clamp_min(1e-12).sqrt()
        received = iq / scale
        timing = self.timing(received) if self.timing is not None and omit != "timing" else None
        damage = self.damage(received) if self.damage is not None else None
        edit_limit = cfg.get("output_edit_rms")
        temporal_limit = cfg["temporal_limit"]
        if damage is not None:
            repair = cfg["repair"]
            strength = torch.ones_like(damage) if omit == "budget" else damage.detach()
            if timing is not None:
                timing = timing._replace(gate=timing.gate * (strength >= repair["timing_min_damage"]))
            edit_limit = repair["clean_edit_rms"] + (repair["max_edit_rms"] - repair["clean_edit_rms"]) * strength
            temporal_limit = temporal_limit + repair["temporal_range"] * strength
        anchor = received if timing is None else timing.advance(received)
        current = anchor if omit == "coarse" else anchor + cfg["coarse_limit"] * self.coarse(anchor)
        action = self.action(anchor, current) if self.action is not None else None
        if isinstance(action, ShortReceiveAction) and omit not in ("physics", "coarse"):
            inverse_dose = 1. if damage is None else strength
            current = current + inverse_dose * (action.inverse(current) - current)
        coarse = current
        if isinstance(action, ModulatedAction):
            if omit == "drift":
                action = action._replace(envelope=torch.ones_like(action.envelope))
            if omit == "wide":
                action = action._replace(echoes=torch.cat((action.echoes[:, :2], torch.zeros_like(action.echoes[:, 2:])), dim=1))
        if timing is not None and action is not None:
            action = TimedReceiveAction(action, timing)
        use_solve = action is not None and omit != "physics"
        if use_solve:
            # Relative receive energy makes the proximal strength independent of packet units.
            relative = power(action.apply(anchor)) / power(received).clamp_min(1e-12)
            weight = cfg["solve_strength"] / relative.clamp(.25, 4.)
        precision = None
        if use_solve and omit != "precision" and "observation_precision" in cfg:
            precision = observation_precision(received, **cfg["observation_precision"])
        repeat = periodic_innovation(anchor) if cfg.get("periodic_innovation", False) and omit != "repeat" else None
        base_action, edit_anchor, rotation = action, anchor, None
        stages = []
        for index, prior in enumerate(self.temporal):
            if use_solve:
                innovation = received - action.apply(current)
                if timing is not None:
                    innovation = timing.advance(innovation)
                if rotation is not None:
                    innovation = innovation * rotation
            else:
                innovation = edit_anchor - current
            temporal = current
            if omit != "temporal":
                time_innovation = innovation
                if repeat is not None:
                    time_innovation = innovation + (repeat if rotation is None else repeat * rotation)
                temporal = temporal + temporal_limit * prior(edit_anchor, current, time_innovation)
            basis = current
            phase_delta, phase_inputs, step_rotation = None, None, None
            gain_innovation = innovation
            if self.phase is not None and omit != "phase":
                if supervise_phase:
                    phase_inputs = current.detach(), innovation.detach(), strength.detach()
                if self.rotate_receiver_frame and omit != "phase_frame":
                    step_rotation = self.phase[index](current, innovation, strength, return_rotation=True)
                    basis = current * step_rotation
                    temporal = temporal * step_rotation
                    gain_innovation = innovation * step_rotation
                    rotation = step_rotation if rotation is None else rotation * step_rotation
                    edit_anchor = anchor * rotation
                    action = PhaseReceiveAction(base_action, rotation)
                else:
                    basis = self.phase[index](current, innovation, strength)
                    phase_delta = basis - current
                    temporal = temporal + phase_delta
            spectral = None
            if self.spectral is not None and omit != "gain":
                gain_basis = current if self.phase_domain == "time" and step_rotation is None else basis
                spectral = self.spectral[index](gain_basis, gain_innovation)
            proposed = temporal if spectral is None else temporal + spectral
            solved = proximal(proposed, received, action, weight, cfg["cg_steps"], precision) if use_solve else proposed
            current = solved
            if edit_limit is not None:
                current = constrain_edit(edit_anchor, current, edit_limit)
            solved_retained, retained = None, None
            if spectral is not None and transport:
                baseline = proximal(temporal, received, action, weight, cfg["cg_steps"], precision) if use_solve else temporal
                solved_retained = (solved - baseline) * scale
                if edit_limit is not None:
                    baseline = constrain_edit(edit_anchor, baseline, edit_limit)
                retained = (current - baseline) * scale
            phase_transport = None
            if transport and step_rotation is not None:
                # Measure this step's phase component with the other proposals fixed.
                phase_transport = tuple((value - value * step_rotation.conj()) * scale
                                        for value in (proposed, solved, current))
            elif transport and phase_delta is not None and self.phase_domain == "time":
                no_phase = proposed - phase_delta
                baseline = proximal(no_phase, received, action, weight, cfg["cg_steps"], precision) if use_solve else no_phase
                after_solve = (solved - baseline) * scale
                if edit_limit is not None:
                    baseline = constrain_edit(anchor, baseline, edit_limit)
                phase_transport = phase_delta * scale, after_solve, (current - baseline) * scale
            stages.append(StageReadout(proposed * scale, current * scale,
                                       None if spectral is None else spectral * scale, solved_retained, retained,
                                       phase_inputs, phase_transport))
        return Restoration(current * scale, coarse * scale, tuple(stages), scale, received, action, timing,
                           damage, edit_limit)

    def forward(self, iq):
        native_complex = iq.is_complex()
        if (native_complex and iq.ndim != 2) or (not native_complex and (iq.ndim != 3 or iq.shape[1] != 2)):
            raise ValueError("Expected complex [B,T] or real [B,2,T] IQ")
        result = self.restore(iq if native_complex else unpack(iq)).restored
        return result if native_complex else channels(result)


def load_restorer(path, *, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = SharedIQRestorer(checkpoint["recipe"]["model"], checkpoint["arm"]).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval().requires_grad_(False)
