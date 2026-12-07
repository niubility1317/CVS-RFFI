
"""Two-stage native IQ restoration with matched prior and observation edits."""

from __future__ import annotations

from math import isfinite, log
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .observation_gain_signal_guard import ObservationSignalGuard
from .shared_iq_restorer import (
    LocalSpectralPrior, ShortActionEstimator, TemporalResidual, TimedReceiveAction, TimingEstimator,
    apply_precision, channels, observation_precision, periodic_innovation, power, proximal, solve_receive_increment, unpack,
)


OBSERVATION_ARMS = ("observation", "observation_variance", "observation_repeat")
GAIN_ARMS = ("prior", *OBSERVATION_ARMS)
ARMS = ("residual", "physics", *GAIN_ARMS)
PROBE_SOLVE_STRENGTH = 3.
PROBE_SOLVE_STEPS = 2
BAND_LOG_VARIANCE_LIMIT = 1.25
SOLVE_STRENGTH_BOUNDS = (.15, 3.)
PHYSICAL_INVERSE_ANCHOR_RIDGE = .05
POST_CORRECTION_NOISE_LIMIT = 1.
SOLVE_RELAXATION_BOUNDS = (.05, 1.5)
PRECISION_GAIN_MODES = ("directional", "scalar")
PRECISION_GAIN_LIMIT = 3.
PRECISION_GAIN_INITIAL = .25
JOINT_UPDATE_MODES = ("undamped", "fixed", "calibrated")
JOINT_STABILITY_MIN = .25
JOINT_STABILITY_FIXED = (1. + JOINT_STABILITY_MIN) / 2.
JOINT_STABILITY_WINDOWS = 16
JOINT_DOSE_LIMIT = 1.25


def rms(value):
    return power(value).clamp_min(1e-12).sqrt()


def real_fraction(value, direction):
    return (direction.conj() * value).real.mean(-1, keepdim=True) / power(direction).clamp_min(1e-12)


def equal_edit(raw, first, second):
    first, second = first - raw, second - raw
    common = torch.minimum(rms(first), rms(second))
    return raw + first * (common / rms(first)), raw + second * (common / rms(second))


def equal_inphase_edit(full, parallel, residual):
    """Match the packet dose using the residual when the learned parallel part vanishes."""
    norm = torch.linalg.vector_norm
    full_norm = norm(full, dim=-1, keepdim=True)
    parallel_norm = norm(parallel, dim=-1, keepdim=True)
    fallback = (full_norm > 0.) & (parallel_norm <= 1e-6 * full_norm)
    direction = torch.where(fallback, residual, parallel)
    direction_norm = norm(direction, dim=-1, keepdim=True)
    denominator = torch.where(direction_norm > 0., direction_norm, torch.ones_like(direction_norm))
    edit = direction * (full_norm / denominator)
    matched = torch.isclose(norm(edit, dim=-1, keepdim=True), full_norm, rtol=1e-4, atol=1e-7)
    return edit, matched, fallback


def zero_head(layer):
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class ReceiveAction(NamedTuple):
    fir: object
    rotation: torch.Tensor
    global_phase: torch.Tensor | None = None
    receive_amplitude: torch.Tensor | None = None
    response_normalizer: torch.Tensor | None = None

    def apply(self, value):
        return self.rotation * self.fir.apply(value)

    def adjoint(self, value):
        return self.fir.adjoint(self.rotation.conj() * value)


class InnovationGain(nn.Module):
    """Apply a signed real gain directly to the current physical residual."""

    def __init__(self, window_size):
        super().__init__()
        self.window_size = window_size
        window = torch.hann_window(window_size) if window_size else None
        self.register_buffer("window", window, persistent=False)
        self.net = nn.Sequential(nn.Conv1d(4, 8, 5, padding=2), nn.SiLU(),
                                 zero_head(nn.Conv1d(8, 1, 3, padding=1)))

    def coefficient(self, residual, projected):
        cross = residual * projected.conj()
        coherence = cross / (residual.abs() * projected.abs()).clamp_min(1e-5)
        levels = torch.stack((residual.abs().log1p(), projected.abs().log1p(),
                              coherence.real, coherence.imag), dim=-2)
        gain = self.net(levels.flatten(0, -3)).reshape_as(residual.real)
        return .35 * gain.tanh()

    def forward(self, received, residual, received_spectrum=None, residual_spectrum=None):
        if self.window is None:
            if received_spectrum is None:
                received_spectrum = torch.fft.fft(received, norm="ortho")
                residual_spectrum = torch.fft.fft(residual, norm="ortho")
            projected = received_spectrum - residual_spectrum
            gain = self.coefficient(residual_spectrum, projected)
            return torch.fft.ifft(gain * residual_spectrum, norm="ortho")
        hop = self.window_size // 2
        waves = torch.cat((residual, received - residual), dim=0)
        spectra = torch.stft(waves, self.window_size, hop_length=hop, window=self.window,
                             pad_mode="constant", normalized=True, onesided=False, return_complex=True)
        innovation, projected = spectra.transpose(-2, -1).chunk(2, dim=0)
        gain = self.coefficient(innovation, projected)
        return torch.istft((gain * innovation).transpose(-2, -1), self.window_size, hop_length=hop,
                           window=self.window, normalized=True, onesided=False,
                           length=residual.shape[-1], return_complex=True)


class TimeFrequencyInnovationGain(nn.Module):
    """Estimate bounded parallel and optional orthogonal edits in the solver's observation frame."""

    def __init__(self, window_size, quadrature):
        super().__init__()
        if not window_size or window_size % 2:
            raise ValueError("Time-frequency gain requires a positive even window")
        self.window_size = window_size
        self.quadrature = quadrature
        self.register_buffer("window", torch.hann_window(window_size), persistent=False)
        self.net = nn.Sequential(
            nn.Conv2d(7, 12, (3, 5), padding=(1, 2)), nn.SiLU(),
            nn.Conv2d(12, 12, (3, 5), padding=(2, 4), dilation=2, groups=12), nn.SiLU(),
            nn.Conv2d(12, 12, 1), nn.SiLU(),
            zero_head(nn.Conv2d(12, 2 if quadrature else 1, 1)),
        )

    def coefficients(self, residual, projected):
        previous = F.pad(residual[:, :-1, :], (0, 0, 1, 0))
        relation = residual * projected.conj() / (residual.abs() * projected.abs()).clamp_min(1e-5)
        temporal = residual * previous.conj() / (residual.abs() * previous.abs()).clamp_min(1e-5)
        levels = (residual.abs().log1p(), projected.abs().log1p(), (residual + projected).abs().log1p())
        features = torch.stack((*levels, relation.real, relation.imag, temporal.real, temporal.imag), dim=1)
        coeff = self.net(features).tanh()
        if self.quadrature:
            gain = torch.complex(coeff[:, 0], coeff[:, 1])
            return .35 * gain / gain.abs().clamp_min(1.)
        return .35 * coeff.squeeze(1)

    def spectrum_and_gain(self, received, residual):
        size = self.window_size
        waves = torch.cat((residual, received - residual), dim=0)
        spectra = torch.stft(waves, size, hop_length=size // 2, window=self.window, pad_mode="constant",
                             normalized=True, onesided=False, return_complex=True)
        innovation, projected = torch.fft.fftshift(spectra, dim=-2).transpose(-2, -1).chunk(2)
        return innovation, self.coefficients(innovation, projected)

    def synthesis(self, spectrum, length):
        size = self.window_size
        spectrum = torch.fft.ifftshift(spectrum.transpose(-2, -1), dim=-2)
        return torch.istft(spectrum, size, hop_length=size // 2, window=self.window,
                           normalized=True, onesided=False, length=length, return_complex=True)

    def forward(self, received, residual):
        spectrum, gain = self.spectrum_and_gain(received, residual)
        return self.synthesis(gain * spectrum, residual.shape[-1])

    def components(self, received, residual, *, inphase=False):
        spectrum, gain = self.spectrum_and_gain(received, residual)
        part = gain.real if inphase else 1j * gain.imag
        length = residual.shape[-1]
        return self.synthesis(gain * spectrum, length), self.synthesis(part * spectrum, length)


class ResidualSolveStrength(nn.Module):
    """Set the observation weight from the current native residual and prior."""

    def __init__(self, initial):
        super().__init__()
        self.lower, self.upper = SOLVE_STRENGTH_BOUNDS
        if not self.lower < initial < self.upper:
            raise ValueError("Initial solve strength must lie within the adaptive interval")
        self.offset = log((initial - self.lower) / (self.upper - initial))
        self.net = nn.Sequential(nn.Linear(6, 12), nn.SiLU(), zero_head(nn.Linear(12, 1)))

    def forward(self, observed, projected, residual, noise, prior_update):
        with torch.no_grad():
            level = rms(observed)
            residual_level = rms(residual)
            noise_level = rms(noise) if noise is not None else torch.zeros_like(level)
            strength = [(value / level).log1p()
                        for value in (residual_level, rms(projected), noise_level, rms(prior_update))]
            alignment = [(value.conj() * residual).real.mean(-1, keepdim=True) / (rms(value) * residual_level)
                         for value in (projected, observed)]
            features = torch.cat((*strength, *alignment), dim=-1)
        return self.lower + (self.upper - self.lower) * (self.net(features) + self.offset).sigmoid()


class PostCorrectionPrecision(nn.Module):
    """Estimate remaining noise power from the observation actually sent to CG."""

    def __init__(self, initial_ridge):
        super().__init__()
        ratio = initial_ridge - PHYSICAL_INVERSE_ANCHOR_RIDGE
        if not 0. < ratio < POST_CORRECTION_NOISE_LIMIT:
            raise ValueError("Initial physical ridge must lie inside the post-correction range")
        self.offset = log(ratio / (POST_CORRECTION_NOISE_LIMIT - ratio))
        self.net = nn.Sequential(nn.Linear(5, 12), nn.SiLU(), zero_head(nn.Linear(12, 1)))

    def forward(self, observed, corrected, projected):
        with torch.no_grad():
            residual = corrected - projected
            level = power(corrected).clamp_min(1e-12)
            levels = [(power(value) / level).log1p()
                      for value in (residual, observed - corrected, projected)]
            alignment = [(value.conj() * residual).real.mean(-1, keepdim=True) / (rms(value) * rms(residual))
                         for value in (corrected, projected)]
            features = torch.cat((*levels, *alignment), dim=-1)
        return POST_CORRECTION_NOISE_LIMIT * (self.net(features) + self.offset).sigmoid()


class SolveRelaxation(nn.Module):
    """Scale the completed CG update from its observed effect."""

    def __init__(self):
        super().__init__()
        self.lower, self.upper = SOLVE_RELAXATION_BOUNDS
        self.offset = log((1. - self.lower) / (self.upper - 1.))
        self.net = nn.Sequential(nn.Linear(6, 12), nn.SiLU(), zero_head(nn.Linear(12, 1)))

    def forward(self, residual, update, action, noise):
        with torch.no_grad():
            projected = action.apply(update)
            before = rms(residual)
            after = rms(residual - projected)
            projected_rms = rms(projected)
            alignment = (residual.conj() * projected).real.mean(-1, keepdim=True) / (before * projected_rms)
            levels = (before.log1p(), rms(update).log1p(), projected_rms.log1p(), rms(noise).log1p(),
                      (before - after) / before, alignment)
        return self.lower + (self.upper - self.lower) * (self.net(torch.cat(levels, dim=1)) + self.offset).sigmoid()


def solve_relaxation_error(amount, update, proposal, target, timing):
    """Project the source reconstruction target onto the completed CG direction."""
    with torch.no_grad():
        if timing is not None:
            update, proposal = timing.apply(update), timing.apply(proposal)
        energy = power(update)
        target_amount = real_fraction(target - proposal, update).clamp(*SOLVE_RELAXATION_BOUNDS)
        reliability = energy / (energy + 1e-4)
    return (reliability * (amount - target_amount).square()).mean()


class ReceiverContext(nn.Module):
    """Condition the shared receive action on time and frequency relationships."""

    def __init__(self, width, phase_features, mode):
        super().__init__()
        if mode not in ("magnitude", "coherent"):
            raise ValueError("Unknown receive context")
        self.mode = mode
        self.phase_features = phase_features
        self.net = nn.Sequential(nn.Linear(4 * (8 + 16), width), nn.SiLU(),
                                 zero_head(nn.Linear(width, 16 + phase_features)))

    def band_features(self, observed, coarse, bands):
        cross = observed * coarse.conj()
        grouped = F.adaptive_avg_pool1d(
            torch.stack((observed.abs().square(), coarse.abs().square(), cross.real, cross.imag), dim=1), bands)
        obs_power, coarse_power, real, imag = grouped.unbind(dim=1)
        denominator = (obs_power * coarse_power).clamp_min(1e-10).sqrt()
        obs_level, coarse_level = obs_power.log1p(), coarse_power.log1p()
        if self.mode == "coherent":
            relationship = real / denominator, imag / denominator
        else:
            relationship = torch.complex(real, imag).abs() / denominator, obs_level - coarse_level
        return torch.stack((obs_level, coarse_level, *relationship), dim=1).flatten(1)

    def forward(self, observed, coarse):
        spectrum = torch.fft.fftshift(torch.fft.fft(torch.cat((observed, coarse)), norm="ortho"), dim=-1)
        observed_spectrum, coarse_spectrum = spectrum.chunk(2)
        time_features = self.band_features(observed, coarse, 8)
        spectral_features = self.band_features(observed_spectrum, coarse_spectrum, 16)
        corrections = self.net(torch.cat((time_features, spectral_features), dim=1)).tanh()
        return corrections.split((16, self.phase_features), dim=1)


class PacketSignalContext(nn.Module):
    """Predict the coherent received signal from local packet context."""

    def __init__(self, mode, width=12, *, local_scale=False):
        super().__init__()
        self.exclude_center = mode == "blind"
        self.local_scale = local_scale
        layers = []
        for dilation in (1, 2, 4, 8):
            layers.extend((nn.ConstantPad1d((2 * dilation, 0), 0.),
                           nn.Conv1d(2 if dilation == 1 else width, width, 3, dilation=dilation),
                           nn.SiLU()))
        self.encoder = nn.Sequential(*layers)
        self.combine = zero_head(nn.Conv1d(2 * width, 2, 1))

    def align(self, directional):
        left, right = directional.chunk(2)
        right = right.flip(-1)
        if self.exclude_center:
            left = F.pad(left[..., :-1], (1, 0))
            right = F.pad(right[..., 1:], (0, 1))
        return left, right

    def forward(self, observed):
        iq = channels(observed)
        directional = torch.cat((iq, iq.flip(-1)))
        if self.local_scale:
            # Normalize each one-sided input from the same causal direction.
            # Alignment then excludes the held-out sample from both scale estimates.
            power = directional.square().sum(dim=1, keepdim=True)
            power = F.avg_pool1d(F.pad(power, (30, 0)), 31, stride=1)
            scale = power.sqrt()
            directional = directional / torch.where(scale > 0., scale, torch.ones_like(scale))
        features = self.align(self.encoder(directional))
        signal = unpack(self.combine(torch.cat(features, dim=1)))
        if self.local_scale:
            left, right = self.align(power)
            signal = signal * ((left + right).squeeze(1) * .5).sqrt()
        return signal


class Stage(nn.Module):
    def __init__(self, width, spectral_width, gain, context_dilation=16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(8, width, 5, padding=2), nn.SiLU(),
            nn.Conv1d(width, width, 5, padding=6, dilation=3), nn.SiLU(),
            nn.Conv1d(width, width, 3, padding=context_dilation, dilation=context_dilation), nn.SiLU(),
        )
        self.prior = zero_head(nn.Conv1d(width, 2, 3, padding=1))
        self.direction = zero_head(nn.Conv1d(width, 2, 3, padding=1)) if gain else None
        self.repeat_gate = None
        self.repeat_limit = .35
        self.spectral_repeat = None
        self.spectral_repeat_limit = 0.
        self.spectral_direction = None
        self.innovation_gain = None
        self.context_gate = None
        self.gain = (nn.Sequential(nn.Conv1d(3, spectral_width, 5, padding=2), nn.SiLU(),
                                   zero_head(nn.Conv1d(spectral_width, 1, 3, padding=1))) if gain else None)

    def features(self, observed, projected, residual, repeat):
        return self.encoder(torch.cat([channels(wave) for wave in (observed, projected, residual, repeat)], dim=1))

    def noise(self, features, received, residual, mode, repeat=None):
        direction, estimate, _ = self.estimate_noise(features, received, residual, mode, repeat)
        return direction, estimate

    def estimate_noise(self, features, received, residual, mode, repeat=None, *, use_innovation=True,
                       context_residual=None):
        # A learned proposal selects a direction from the received residual and its context.
        direction = unpack(self.direction(features).tanh()) * .35
        if context_residual is not None:
            gate = .75 * self.context_gate(features).squeeze(1).tanh()
            direction = direction + gate * context_residual
        if self.spectral_direction is not None:
            direction = direction + .35 * self.spectral_direction(received, received - residual, residual)
        if self.repeat_gate is not None:
            direction = direction - self.repeat_limit * self.repeat_gate(features).squeeze(1).tanh() * repeat
        spectrum = torch.fft.fft(direction, norm="ortho")
        received_spectrum = torch.fft.fft(received, norm="ortho")
        residual_spectrum = torch.fft.fft(residual, norm="ortho")
        if self.spectral_repeat is not None:
            repeat_spectrum = torch.fft.fft(repeat, norm="ortho")
            context = torch.stack([wave.abs().log1p() for wave in
                                   (repeat_spectrum, received_spectrum, residual_spectrum)], 1)
            coefficient = self.spectral_repeat_limit * self.spectral_repeat(context).squeeze(1).tanh()
            spectrum = spectrum - coefficient * repeat_spectrum
        levels = torch.stack([wave.abs().log1p() for wave in (spectrum, received_spectrum, residual_spectrum)], 1)
        gain = (self.gain(levels).squeeze(1) + .55).tanh()
        estimate = torch.fft.ifft(gain * spectrum, norm="ortho")
        innovation_edit = None
        if use_innovation and self.innovation_gain is not None:
            innovation_edit = self.innovation_gain(received, residual, received_spectrum, residual_spectrum)
            estimate = estimate + innovation_edit
        if mode == "fixed_rms":
            # Use one signed real coefficient per packet, at the learned estimate's RMS.
            sign = torch.where(real_fraction(estimate, direction) < 0., -1., 1.)
            estimate = direction * sign * rms(estimate) / rms(direction)
            innovation_edit = None
        return direction, estimate, innovation_edit


def packet_inner(a, b):
    return (a.conj() * b).mean(-1, keepdim=True)


class ResidualPrecision(NamedTuple):
    base: torch.Tensor
    weighted_template: torch.Tensor
    energy: torch.Tensor
    features: torch.Tensor
    innovation_projection: torch.Tensor
    signal_projection: torch.Tensor

    def operator(self, gamma, geometry):
        coefficient = gamma / (1. + gamma * self.energy)
        fraction = coefficient * self.energy
        if geometry == "scalar":
            return (1. - fraction) * self.base
        weighted = self.weighted_template

        def apply(x):
            projection = packet_inner(weighted, x).real
            return apply_precision(x, self.base) - coefficient * weighted * projection

        return apply


def remaining_precision(signal, residual, context_remainder, base):
    """Build a unit-bounded nuisance template orthogonal to the predicted RX signal."""
    weighted_signal = apply_precision(signal, base)
    weighted_context = apply_precision(context_remainder, base)
    signal_energy = packet_inner(signal, weighted_signal).real.clamp_min(0.)
    overlap = packet_inner(weighted_signal, context_remainder)
    denominator = torch.where(signal_energy > 0., signal_energy, 1.)
    projection = overlap / denominator
    template = context_remainder - projection * signal
    weighted_template = weighted_context - projection * weighted_signal
    gain_norm = (packet_inner(template, weighted_template).real.clamp_min(0.) + 1e-6).sqrt()
    template, weighted_template = template / gain_norm, weighted_template / gain_norm
    energy = packet_inner(template, weighted_template).real.clamp(0., 1.)
    innovation_projection = packet_inner(weighted_template, residual).real
    innovation_energy = packet_inner(residual, apply_precision(residual, base)).real.clamp_min(0.)
    context_energy = packet_inner(context_remainder, weighted_context).real.clamp_min(0.)
    features = torch.cat((
        innovation_energy.log1p(), context_energy.log1p(), signal_energy.log1p(),
        innovation_projection / (energy * innovation_energy + 1e-6).sqrt(),
        overlap.abs() / (signal_energy * context_energy + 1e-6).sqrt(), energy,
    ), -1)
    return ResidualPrecision(base, weighted_template, energy, features, innovation_projection,
                             packet_inner(weighted_template, signal).abs())


class PrecisionGain(nn.Module):
    def __init__(self, limit=PRECISION_GAIN_LIMIT):
        super().__init__()
        if not 0. < limit <= PRECISION_GAIN_LIMIT:
            raise ValueError("Precision gain needs a positive ceiling within the stable solver interval")
        self.limit = limit
        self.net = nn.Sequential(nn.Linear(6, 12), nn.SiLU(), zero_head(nn.Linear(12, 1)))
        initial = min(PRECISION_GAIN_INITIAL, limit / 2.)
        nn.init.constant_(self.net[-1].bias, log(initial / (limit - initial)))

    def forward(self, features):
        return self.limit * self.net(features).sigmoid()

    def calibration(self, template, remaining_noise):
        a = template.innovation_projection.detach()
        a_noise = packet_inner(template.weighted_template.detach(), remaining_noise.detach()).real
        cap = self.limit / (1. + self.limit)
        expected = (a * a_noise / (a.square() + 1e-6)).clamp(0., cap)
        energy = template.energy.detach()
        gamma = self(template.features.detach())
        dose = (gamma * energy) / (1. + gamma * energy)
        loss = F.huber_loss(dose, expected, reduction="none", delta=.1)
        return (loss * a.square() / (a.square() + .01)).mean()


class PrecisionRead(NamedTuple):
    gamma: torch.Tensor
    fraction: torch.Tensor
    weighted_template: torch.Tensor
    signal_projection: torch.Tensor


def joint_local_inner(left, right):
    product = (left.conj() * right).real.unsqueeze(1)
    return F.adaptive_avg_pool1d(product, JOINT_STABILITY_WINDOWS)


class JointStability(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(4, 12, 3, padding=1), nn.SiLU(), zero_head(nn.Conv1d(12, 1, 1)))

    def forward(self, proposal, physical, residual):
        prior_power = joint_local_inner(proposal, proposal)
        physical_power = joint_local_inner(physical, physical)
        alignment = joint_local_inner(proposal, physical) / (prior_power * physical_power + 1e-8).sqrt()
        energy = joint_local_inner(residual, residual)
        features = torch.cat((prior_power.log1p(), physical_power.log1p(), alignment.clamp(-1., 1.), energy.log1p()), dim=1)
        return JOINT_STABILITY_MIN + (1. - JOINT_STABILITY_MIN) * self.net(features).sigmoid()


def joint_stability_error(fraction, update, target):
    energy = joint_local_inner(update, update)
    ideal = (joint_local_inner(update, target) / energy.clamp_min(1e-6)).clamp(JOINT_STABILITY_MIN, 1.)
    usable = energy / (energy + 1e-4)
    return (F.smooth_l1_loss(fraction, ideal, reduction="none", beta=.1) * usable).mean()


class JointDose(nn.Module):
    """Choose the strength of the learned RHS from the current observation and equation."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6, 12), nn.SiLU(), zero_head(nn.Linear(12, 1)))

    def forward(self, features):
        return JOINT_DOSE_LIMIT * self.net(features).sigmoid()

    def features(self, innovation, direct_noise, residual, measurement_rhs, learned_rhs):
        overlap = (measurement_rhs.conj() * learned_rhs).real.mean(-1, keepdim=True)
        alignment = overlap / (power(measurement_rhs) * power(learned_rhs) + 1e-10).sqrt()
        levels = [power(x).log1p() for x in (innovation, direct_noise, residual, measurement_rhs, learned_rhs)]
        return torch.cat((*levels, alignment.clamp(-1., 1.)), dim=-1)


def joint_dose_target(equation, measurement_rhs, learned_rhs, intended_update):
    """Project the legal source update onto the learned term in the joint H metric."""
    direction = solve_receive_increment(learned_rhs, equation.action, equation.weight, equation.steps,
                                        equation.precision, diagonal=equation.diagonal)
    energy = (learned_rhs.conj() * direction).real.mean(-1, keepdim=True).clamp_min(0.)
    alignment = (learned_rhs.conj() * intended_update - direction.conj() * measurement_rhs).real.mean(-1, keepdim=True)
    ideal = (alignment / energy.clamp_min(1e-8)).clamp(0., JOINT_DOSE_LIMIT)
    return ideal, energy / (energy + 1e-6)


class PostCorrectionRead(NamedTuple):
    observation: torch.Tensor
    noise_ratio: torch.Tensor


class StageRead(NamedTuple):
    direction: torch.Tensor | None
    noise: torch.Tensor | None
    transport: torch.Tensor | None
    trajectory: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None
    log_band_variance: torch.Tensor | None = None
    innovation_edit: torch.Tensor | None = None
    solve_weight: torch.Tensor | None = None
    quadrature_edit: torch.Tensor | None = None
    inphase_dose_match: torch.Tensor | None = None
    inphase_fallback: torch.Tensor | None = None
    solve_relaxation: torch.Tensor | None = None
    precision_gain: PrecisionRead | None = None
    joint_stability: torch.Tensor | None = None
    equation: JointEquation | None = None
    joint_dose: torch.Tensor | None = None
    observation_offset: torch.Tensor | None = None
    post_correction: PostCorrectionRead | None = None
    repeat_evidence: torch.Tensor | None = None
    spectral_evidence: torch.Tensor | None = None


class JointEquation(NamedTuple):
    state: torch.Tensor
    prior_rhs: torch.Tensor
    observation_rhs: torch.Tensor
    action: object
    weight: object
    steps: int
    precision: object
    diagonal: torch.Tensor | None

    def solve(self, rhs):
        return self.state + solve_receive_increment(rhs, self.action, self.weight, self.steps, self.precision,
                                                    diagonal=self.diagonal)


class RefinedActionRead(NamedTuple):
    signal_prediction: torch.Tensor | None
    probe_forward: torch.Tensor | None
    probe_adjoint: torch.Tensor | None
    phase_rotation: torch.Tensor


class Restoration(NamedTuple):
    restored: torch.Tensor
    coarse: torch.Tensor
    stages: tuple[StageRead, ...]
    signal_prediction: torch.Tensor | None
    timing_logit: torch.Tensor
    variance: torch.Tensor | None
    phase_rotation: torch.Tensor | None
    global_phase: torch.Tensor | None
    normal_equation_noise_error: torch.Tensor | None = None
    receive_amplitude: torch.Tensor | None = None
    response_normalizer: torch.Tensor | None = None
    probe_forward: torch.Tensor | None = None
    probe_adjoint: torch.Tensor | None = None
    projected_direction_error: torch.Tensor | None = None
    projected_dose_error: torch.Tensor | None = None
    probe_solution: torch.Tensor | None = None
    source_signal_solution: torch.Tensor | None = None
    gain_residual_error: torch.Tensor | None = None
    solve_direction_error: torch.Tensor | None = None
    context_signal: torch.Tensor | None = None
    timing: object | None = None
    solve_relaxation_error: torch.Tensor | None = None
    precision_gain_error: torch.Tensor | None = None
    joint_stability_error: torch.Tensor | None = None
    joint_dose_error: torch.Tensor | None = None
    refined_action: RefinedActionRead | None = None
    receive_refinement_ratio: torch.Tensor | None = None


def spectral_band_power(wave, bands):
    spectrum = torch.fft.fftshift(torch.fft.fft(wave, norm="ortho"), dim=-1)
    return F.adaptive_avg_pool1d(spectrum.abs().square(), bands)


def relative_band_log_variance(wave, bands):
    band_power = spectral_band_power(wave[:, None], bands).squeeze(1)
    level = band_power.mean(-1, keepdim=True)
    return ((band_power + .001) / (level + .001)).log().clamp(-BAND_LOG_VARIANCE_LIMIT, BAND_LOG_VARIANCE_LIMIT)


class BandReliability(nn.Module):
    """Reweight the observed frequency bands at fixed mean precision."""

    def __init__(self, bands):
        super().__init__()
        self.bands = bands
        self.net = nn.Sequential(nn.Conv1d(3, 8, 3, padding=1), nn.SiLU(),
                                 zero_head(nn.Conv1d(8, 1, 3, padding=1)))

    def forward(self, observed, innovation, disturbance, base_precision):
        wave = torch.stack((observed, innovation, disturbance), dim=1)
        levels = spectral_band_power(wave, self.bands).log1p()
        log_variance = BAND_LOG_VARIANCE_LIMIT * self.net(levels).squeeze(1).tanh()
        band_weight = F.interpolate((-log_variance).exp().unsqueeze(1),
                                    size=observed.shape[-1], mode="nearest").squeeze(1)
        weight = base_precision * torch.fft.ifftshift(band_weight, dim=-1)
        return weight / weight.mean(-1, keepdim=True), log_variance


def frozen_noise_projection(action, precision):
    channel, timing = action.channel, action.timing
    frozen = TimedReceiveAction(
        channel._replace(fir=channel.fir._replace(response=channel.fir.response.detach()),
                         rotation=channel.rotation.detach()),
        timing._replace(gate=timing.gate.detach()),
    )
    precision = precision.detach() if precision is not None else None
    return frozen, precision


def normal_equation_noise_error(estimate, reference, action, precision, *, minimum_power=1e-8):
    """Compare the noise terms entering the normal equation, at fixed A and W."""
    frozen, precision = frozen_noise_projection(action, precision)
    expected = frozen.adjoint(apply_precision(reference, precision))
    error = frozen.adjoint(apply_precision(estimate - reference, precision))
    return (power(error) / power(expected).clamp_min(minimum_power)).mean()


def delivered_disturbance_error(estimate, reference, residual, action, precision, weight, steps):
    """Match the finite-CG update attributed to the source disturbance at fixed A and W."""
    frozen, precision = frozen_noise_projection(action, precision)
    origin = torch.zeros_like(residual)
    with torch.no_grad():
        baseline = proximal(origin, origin, frozen, weight, steps, precision, observation_residual=residual)
        expected = proximal(origin, origin, frozen, weight, steps, precision,
                            observation_residual=residual + reference)
        reference_power = power(expected - baseline)
    predicted = proximal(origin, origin, frozen, weight, steps, precision, observation_residual=residual + estimate)
    return (power(predicted - expected) / reference_power.clamp_min(.01)).mean()


def first_step_strength_error(weight, residual, target_update, action, precision):
    """Match the strength's first CG step to the best feasible step toward known source IQ."""
    lower, upper = SOLVE_STRENGTH_BOUNDS
    with torch.no_grad():
        gradient = action.adjoint(apply_precision(residual, precision))
        energy = power(gradient)
        projected = action.apply(gradient)
        curvature = (projected.conj() * apply_precision(projected, precision)).real.mean(-1, keepdim=True)
        curvature = curvature.clamp_min(0.) / energy.clamp_min(1e-12)
        low_step = lower / (1. + lower * curvature)
        high_step = upper / (1. + upper * curvature)
        desired = real_fraction(target_update, gradient).clamp(min=low_step, max=high_step)
        width = (high_step - low_step).clamp_min(1e-6)
    step = weight / (1. + weight * curvature)
    return (((step - desired) / width).square() * (energy > 1e-12)).mean()


def normal_equation_direction_error(estimate, reference, action, precision):
    """Match the complex direction of the correction entering the solver."""
    frozen, precision = frozen_noise_projection(action, precision)
    expected = frozen.adjoint(apply_precision(reference, precision))
    predicted = frozen.adjoint(apply_precision(estimate, precision))
    target_power = power(expected)
    predicted_rms = (power(predicted) + 1e-4 * target_power + 1e-8).sqrt()
    alignment = (predicted.conj() * expected).real.mean(-1, keepdim=True)
    loss = 1. - alignment / (predicted_rms * target_power.clamp_min(1e-12).sqrt())
    return (loss * (target_power > 1e-12)).mean()


def noise_dose_error(estimate, reference, action=None, precision=None):
    """Fit only the nonnegative amplitude along the current noise direction."""
    amplitude = torch.linalg.vector_norm(estimate, dim=-1, keepdim=True) / estimate.shape[-1]**.5
    with torch.no_grad():
        direction = estimate / amplitude.clamp_min(1e-12)
        if action is not None:
            frozen, precision = frozen_noise_projection(action, precision)
            direction = frozen.adjoint(apply_precision(direction, precision))
            reference = frozen.adjoint(apply_precision(reference, precision))
        transfer = torch.linalg.vector_norm(direction, dim=-1, keepdim=True) / estimate.shape[-1]**.5
        unit = direction / transfer.clamp_min(1e-12)
        target = (unit.conj() * reference).real.mean(-1, keepdim=True).clamp_min(0.)
    return (amplitude * transfer - target).square().mean()


def radial_prior_activation(logits):
    radius = logits.abs()
    amount = radius.tanh() / radius.clamp_min(1e-12)
    return logits * torch.where(radius > 1e-12, amount, 1.)


def cartesian_prior_activation(logits):
    bounded = torch.complex(logits.real.tanh(), logits.imag.tanh())
    return bounded / bounded.abs().clamp_min(1.)


PRIOR_ACTIVATIONS = {"complex": torch.tanh, "radial": radial_prior_activation, "cartesian": cartesian_prior_activation}


@torch.no_grad()
def spectral_floor_evidence(observed, window):
    """Return a negative disturbance direction estimated from the packet's local spectrum."""
    n_fft = len(window)
    hop = n_fft // 2
    spectrum = torch.stft(observed, n_fft, hop, window=window, pad_mode="constant",
                          normalized=True, return_complex=True)
    energy = spectrum.abs().square()
    # The 20th percentile of exponential noise power is -log(0.8) times its mean.
    floor = energy.flatten(1).quantile(.2, dim=-1)[:, None, None] / -log(.8)
    local_energy = F.avg_pool2d(energy[:, None], 3, stride=1, padding=1,
                                count_include_pad=False)[:, 0]
    fraction = (floor / local_energy.clamp_min(1e-12)).clamp(max=1.)
    return torch.istft(-fraction * spectrum, n_fft, hop, window=window, normalized=True,
                       return_complex=True, length=observed.shape[-1])


class ObservationGainRestorer(nn.Module):
    """Use the same parameters at every length and accept native complex or I/Q input."""

    def __init__(self, config, arm="observation"):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"Unknown arm {arm}")
        self.arm, self.config = arm, dict(config)
        width = config["width"]
        self.coarse = TemporalResidual(2, width, context_dilation=8)
        zero_head(self.coarse.net[-1])
        self.timing = TimingEstimator(config["timing_delay"], width,
                                      continuous=config.get("continuous_timing", False),
                                      spectral=config.get("spectral_timing", False))
        self.stage = Stage(width, config["spectral_width"], arm in GAIN_ARMS,
                           context_dilation=config.get("stage_context_dilation", 16))
        if arm != "residual":
            self.fir = ShortActionEstimator(width, regularization=.2, tap_limit=config.get("tap_limit", .18),
                                            half_width=config.get("action_half_width", 3))
            zero_head(self.fir.net[-1])
            phase_features = 14 if config.get("phase_context") == "long" else 8
            phase_outputs = 3 if config.get("global_phase", False) else 2
            self.phase = nn.Sequential(nn.Linear(phase_features, width), nn.SiLU(), zero_head(nn.Linear(width, phase_outputs)))
        # Initialize variant-specific layers after the shared weights for paired starts.
        self.variance = zero_head(nn.Linear(width, 1)) if arm == "observation_variance" else None
        if self.variance is not None:
            nn.init.constant_(self.variance.bias, -5.)
        if arm == "observation_repeat" or config.get("repeat_direction_limit") is not None:
            self.stage.repeat_gate = zero_head(nn.Conv1d(width, 1, 3, padding=1))
            self.stage.repeat_limit = config.get("repeat_direction_limit", .35)
        if config.get("repeat_spectral_limit") is not None:
            spectral_width = config["spectral_width"]
            self.stage.spectral_repeat = nn.Sequential(
                nn.Conv1d(3, spectral_width, 5, padding=2), nn.SiLU(),
                zero_head(nn.Conv1d(spectral_width, 1, 3, padding=1)))
            self.stage.spectral_repeat_limit = config["repeat_spectral_limit"]
        if config.get("stage_stft_windows") is not None:
            self.stage.spectral_direction = LocalSpectralPrior(config["spectral_width"], config["stage_stft_windows"])
            zero_head(self.stage.spectral_direction.net[-1])
        self.receive_gain = (zero_head(nn.Linear(phase_features, 1))
                             if arm != "residual" and config.get("action_gain_limit") else None)
        if config.get("normalize_receive_response") and self.receive_gain is None:
            raise ValueError("Response normalization requires the separate receive amplitude head")
        if config.get("band_reliability") and arm not in OBSERVATION_ARMS:
            raise ValueError("Band reliability requires the observation restoration path")
        self.band_reliability = BandReliability(config["precision"]["bands"]) if config.get("band_reliability") else None
        self.innovation_at_solve = config.get("innovation_at_solve", False)
        precision_mode = config.get("precision_gain")
        activation = config.get("prior_activation", "complex")
        if activation not in PRIOR_ACTIVATIONS:
            raise ValueError(f"Unknown two-stage prior activation: {activation}")
        self.prior_activation = PRIOR_ACTIVATIONS[activation]
        self.precision_gain = (PrecisionGain(config.get("precision_gain_limit", PRECISION_GAIN_LIMIT))
                               if precision_mode is not None else None)
        self.joint_update = config.get("joint_update")
        context = config.get("innovation_context")
        if self.joint_update is not None and (
            self.joint_update not in JOINT_UPDATE_MODES
            or not (precision_mode == "directional" or
                    (precision_mode is None and context == "time_frequency_real"))
        ):
            raise ValueError("Joint updates require directional precision or real time-frequency gain")
        self.joint_stability = JointStability() if self.joint_update == "calibrated" else None
        if precision_mode is not None:
            if (precision_mode not in PRECISION_GAIN_MODES or not self.innovation_at_solve
                    or arm not in OBSERVATION_ARMS or config.get("context_signal_mode") != "blind"
                    or config.get("context_signal_scale") != "causal_rms" or self.variance is not None
                    or config.get("adaptive_solve_strength") or config.get("solve_relaxation")
                    or config.get("band_reliability") or config.get("bound_noise_by_innovation")
                    or context is not None or "innovation_gain_window" in config):
                raise ValueError("Precision gain requires the fixed blind-context observation solve")
        elif context is not None:
            if context not in ("time_frequency_real", "time_frequency_complex") or not self.innovation_at_solve:
                raise ValueError("Time-frequency gain belongs to the observation solver residual")
            if arm not in OBSERVATION_ARMS:
                raise ValueError("Time-frequency gain requires the observation restoration path")
            self.stage.innovation_gain = TimeFrequencyInnovationGain(
                config["innovation_gain_window"], quadrature=context == "time_frequency_complex")
        elif "innovation_gain_window" in config:
            if arm not in OBSERVATION_ARMS:
                raise ValueError("Direct residual gain requires the observation restoration path")
            self.stage.innovation_gain = InnovationGain(config["innovation_gain_window"])
        elif self.innovation_at_solve:
            raise ValueError("Residual gain in the solver requires an innovation gain window")
        adaptive = config.get("adaptive_solve_strength", False)
        if adaptive and (not self.innovation_at_solve or self.variance is not None):
            raise ValueError("Adaptive solve strength requires the residual-gain solver")
        self.solve_strength_head = ResidualSolveStrength(config["solve_strength"]) if adaptive else None
        relax = config.get("solve_relaxation", False)
        if relax and (not self.innovation_at_solve or adaptive or self.variance is not None):
            raise ValueError("CG relaxation requires a fixed-strength observation solve")
        self.solve_relaxation_head = SolveRelaxation() if relax else None
        context_mode = config.get("context_signal_mode")
        self.signal_context = None
        if context_mode is not None:
            if context_mode not in ("blind", "center") or arm not in OBSERVATION_ARMS or not self.innovation_at_solve:
                raise ValueError("Signal context requires the learned observation-solver path")
            scale_mode = config.get("context_signal_scale", "native")
            if scale_mode not in ("native", "causal_rms"):
                raise ValueError("Unknown signal context scale")
            self.signal_context = PacketSignalContext(context_mode, local_scale=scale_mode == "causal_rms")
            self.stage.context_gate = zero_head(nn.Conv1d(width, 1, 1))
        receiver_context = config.get("receiver_context")
        self.receiver_context = (ReceiverContext(width, phase_features, receiver_context)
                                 if receiver_context is not None and arm in OBSERVATION_ARMS else None)
        if receiver_context is not None and self.receiver_context is None:
            raise ValueError("Receive context requires the observation restoration path")
        self.joint_dose = JointDose() if config.get("joint_dose_head") else None
        if self.joint_dose is not None and (self.joint_update != "fixed" or context != "time_frequency_real"):
            raise ValueError("Joint dose requires fixed damping and time-frequency real gain")
        self.second_stage_measurement = config.get("second_stage_measurement")
        if self.second_stage_measurement is not None and (
            self.second_stage_measurement not in ("original", "carried")
            or self.joint_dose is None or arm not in OBSERVATION_ARMS
        ):
            raise ValueError("Second-stage measurement requires a fixed joint-dose observation solve")
        self.physical_inverse_ridge = config.get("physical_inverse_ridge")
        if self.physical_inverse_ridge is not None and (
            not isfinite(self.physical_inverse_ridge)
            or self.physical_inverse_ridge < PHYSICAL_INVERSE_ANCHOR_RIDGE
            or self.joint_dose is None or arm != "observation"
            or config.get("observation_frame") or self.band_reliability is not None
            or adaptive or relax
        ):
            raise ValueError("Physical inversion requires native output and an unweighted fixed joint-dose solve")
        self.repeat_peaks = config.get("repeat_peaks", 1)
        spectral_size = config.get("spectral_noise_window")
        self.register_buffer("spectral_noise_window",
                             None if spectral_size is None else torch.hann_window(spectral_size),
                             persistent=False)
        self.refine_receive_action = config.get("refine_receive_action", False)
        self.refine_on_carried_observation = config.get("refine_on_carried_observation", False)
        if self.refine_on_carried_observation and (
            not self.refine_receive_action or self.second_stage_measurement != "carried"
        ):
            raise ValueError("Carried receiver refinement requires a carried solve and an active refinement")
        if self.refine_receive_action and self.physical_inverse_ridge is None:
            raise ValueError("Receive action refinement requires the joint physical inverse")
        guard = config.get("observation_signal_guard")
        if guard is not None and (self.joint_update != "fixed" or context != "time_frequency_real"):
            raise ValueError("Observation signal protection requires the joint time-frequency real-gain solve")
        self.observation_signal_guard = ObservationSignalGuard(guard) if guard is not None else None
        self.post_correction_precision = None
        if config.get("post_correction_precision"):
            if self.physical_inverse_ridge is None:
                raise ValueError("Post-correction precision requires the physical inverse")
            self.post_correction_precision = PostCorrectionPrecision(self.physical_inverse_ridge)

    def prior_delta(self, features, timing):
        logits = unpack(self.stage.prior(features))
        return self.config["prior_limit"] * timing.advance(self.prior_activation(logits))

    def receive_action(self, anchor, coarse, timing, repeat, *, context_off=False):
        lags = (1, 4, 16)
        if self.config.get("phase_context") == "long":
            lags += tuple(anchor.shape[-1] // divisor for divisor in (32, 16, 8))
        local = [(anchor[:, lag:] * anchor[:, :-lag].conj()).sum(-1) / anchor.shape[-1]
                 for lag in lags]
        moments = torch.stack(local, -1)
        features = torch.cat((moments.real, moments.imag, power(repeat), power(coarse - anchor)), -1)
        fir_offset = None
        if self.receiver_context is not None and not context_off:
            fir_offset, phase_offset = self.receiver_context(anchor, coarse)
            features = features + phase_offset
        parameters = self.phase(features)
        position = torch.linspace(-1, 1, anchor.shape[-1], device=anchor.device)
        components = parameters.tanh().split(1, -1)
        ramp, curve = components[:2]
        angle = 3.14 * self.config.get("phase_cycles", 2.) * ramp * position + 1.57 * curve * position.square()
        global_phase = None
        if self.config.get("global_phase", False):
            global_phase = torch.pi * components[2]
            angle = angle + global_phase
        rotation = torch.polar(torch.ones_like(angle), angle)
        fir = self.fir(anchor, coarse, fir_offset)
        amplitude = normalizer = None
        if self.receive_gain is not None:
            amplitude = (log(self.config["action_gain_limit"]) * self.receive_gain(features).tanh()).exp()
            if self.config.get("normalize_receive_response"):
                # Assign packet-level scale to the amplitude head, including FIR and timing edge effects.
                shape = TimedReceiveAction(ReceiveAction(fir, rotation), timing)
                normalizer = (rms(shape.apply(anchor)) / rms(anchor)).clamp_min(.125)
            rotation = amplitude * rotation if normalizer is None else (amplitude / normalizer) * rotation
        channel = ReceiveAction(fir, rotation, global_phase, amplitude, normalizer)
        return TimedReceiveAction(channel, timing)

    def _restore(self, iq, *, gain_mode="learned", transport=False, reference=None,
                 known_noise=None, known_action=None, capture=False, physics_off=False, noise_supervision=None,
                 action_probe=None, probe_adjoint=False, adjoint_action_probe=None, direction_supervision=None, dose_supervision=None,
                 probe_observation=None, source_signal=None, detach_signal_prior=True, solve_gain_mode="learned",
                 gain_residual_target=None, gain_residual_space="observation", solve_direction_target=None,
                 fixed_solve_weight=None, context_off=False, solve_relaxation_target=None,
                 fixed_solve_relaxation=None, receiver_context_off=False, second_prior_fraction=None,
                 second_prior_transform=None, joint_stability_target=None, fixed_joint_stability=False,
                 capture_joint=False, joint_learned_transform=None, joint_dose_reference=None,
                 fixed_joint_dose=None, fixed_post_correction_ridge=None, known_solve_action=None,
                 refine_action_off=False, single_repeat=False, reestimate_from_raw=False,
                 periodic_noise_evidence=False):
        cfg = self.config
        precision_gain = self.precision_gain
        signal_guard = self.observation_signal_guard
        post_correction_precision = self.post_correction_precision
        if fixed_post_correction_ridge is not None and (
            post_correction_precision is None or physics_off
            or not PHYSICAL_INVERSE_ANCHOR_RIDGE <= fixed_post_correction_ridge <= (
                PHYSICAL_INVERSE_ANCHOR_RIDGE + POST_CORRECTION_NOISE_LIMIT
            )
        ):
            raise ValueError("Fixed post-correction ridge requires an active physical inverse and a bounded ridge")
        if isinstance(known_solve_action, tuple) and not hasattr(known_solve_action, "apply"):
            if len(known_solve_action) != 2:
                raise ValueError("A staged solve-only action must specify two stages")
            solve_only_actions = known_solve_action
        else:
            solve_only_actions = (known_solve_action, known_solve_action)
        if any(item is not None for item in solve_only_actions) and (
            self.physical_inverse_ridge is None or post_correction_precision is not None
            or known_action is not None or physics_off or joint_dose_reference is not None
        ):
            raise ValueError("A solve-only action requires the fixed physical inverse without an action or dose target")
        if capture_joint and (not capture or self.joint_update is None or physics_off):
            raise ValueError("A joint equation readout requires captured active joint solves")
        if self.joint_dose is not None and (transport or joint_learned_transform is not None):
            raise ValueError("The joint dose path requires its own learned RHS readout")
        fixed_doses = fixed_joint_dose if isinstance(fixed_joint_dose, tuple) else (fixed_joint_dose,) * 2
        if fixed_joint_dose is not None and (
            self.joint_dose is None or physics_off or len(fixed_doses) != 2
            or any(dose is not None and not 0. <= dose <= JOINT_DOSE_LIMIT for dose in fixed_doses)
        ):
            raise ValueError("Fixed joint dose requires two bounded stage doses and an active dose head")
        if joint_dose_reference is not None and (
            self.joint_dose is None or joint_dose_reference.shape != iq.shape or physics_off
            or fixed_joint_dose is not None or known_noise is not None or known_action is not None
            or gain_mode != "learned" or solve_gain_mode != "learned"
        ):
            raise ValueError("Joint dose supervision requires the native learned source equation")
        if joint_learned_transform is not None and (
            self.joint_update != "fixed" or cfg.get("innovation_context") != "time_frequency_real"
            or gain_mode != "learned" or solve_gain_mode != "learned" or physics_off or transport or capture_joint
            or known_noise is not None or known_action is not None or gain_residual_target is not None
        ):
            raise ValueError("A learned RHS intervention requires the frozen fixed joint real-gain solve")
        if adjoint_action_probe is not None and (not probe_adjoint or action_probe is None or adjoint_action_probe.shape != iq.shape):
            raise ValueError("A separate adjoint probe requires paired forward and receiver-space inputs")
        if precision_gain is not None and solve_gain_mode not in ("learned", "off", "fixed_precision_gain", "other_precision_geometry"):
            raise ValueError("Invalid precision-gain readout")
        if joint_stability_target is not None and (
            self.joint_stability is None or fixed_joint_stability or joint_stability_target.shape != iq.shape
            or known_action is not None or known_noise is not None or gain_mode != "learned" or physics_off
            or solve_gain_mode != "learned"
        ):
            raise ValueError("Joint stability calibration requires native matched source IQ")
        if gain_residual_space == "solve_direct" and (
            precision_gain is None or (gain_residual_target is not None and (context_off or known_action is not None))
        ):
            raise ValueError("Direct delivered supervision requires the native precision gain")
        if gain_residual_space == "paired_observation" and (
            precision_gain is not None or cfg.get("innovation_context") != "time_frequency_real"
            or self.joint_update is None or gain_residual_target is None
        ):
            raise ValueError("Paired calibration requires a source observation and joint real gain")
        if isinstance(known_noise, tuple) and (len(known_noise) != 2 or any(value.shape != iq.shape for value in known_noise)):
            raise ValueError("A stage-specific known noise intervention requires two native IQ tensors")
        supervised = any(value is not None for value in (noise_supervision, direction_supervision, dose_supervision))
        if supervised and (self.arm not in OBSERVATION_ARMS or known_noise is not None
                           or known_action is not None or gain_mode != "learned" or physics_off):
            raise ValueError("Noise supervision requires the learned observation and solver path")
        if gain_residual_target is not None and (
            not self.innovation_at_solve or gain_residual_target.shape != iq.shape
            or gain_residual_space not in ("observation", "adjoint", "solve_gain", "solve_total", "solve_direct",
                                          "paired_observation")
            or known_noise is not None or known_action is not None or physics_off
            or gain_mode != "learned" or solve_gain_mode != "learned"
        ):
            raise ValueError("Gain supervision requires a matched native signal and the learned solve gain")
        adaptive = self.solve_strength_head is not None
        loss_in_solve = gain_residual_target is not None and gain_residual_space in ("solve_gain", "solve_total", "solve_direct")
        if loss_in_solve and (adaptive or self.variance is not None or cfg.get("bound_noise_by_innovation")):
            raise ValueError("Delivered disturbance supervision requires the fixed unbounded observation path")
        gain_head = self.stage.innovation_gain
        quadrature_head = isinstance(gain_head, TimeFrequencyInnovationGain) and gain_head.quadrature
        if solve_gain_mode == "inphase_equal" and not quadrature_head:
            raise ValueError("The equal-dose in-phase intervention requires the quadrature estimator")
        if fixed_solve_weight is not None and (
            not adaptive or not SOLVE_STRENGTH_BOUNDS[0] <= fixed_solve_weight <= SOLVE_STRENGTH_BOUNDS[1]
        ):
            raise ValueError("Fixed readout strength must belong to the registered adaptive interval")
        if solve_direction_target is not None and (
            not adaptive or solve_direction_target.shape != iq.shape or fixed_solve_weight is not None
            or known_noise is not None or known_action is not None or physics_off
            or gain_mode != "learned" or solve_gain_mode != "learned"
        ):
            raise ValueError("Solve direction supervision requires the learned native observation path")
        relax = self.solve_relaxation_head is not None
        if fixed_solve_relaxation is not None and (
            not relax or len(fixed_solve_relaxation) != 2
            or any(not SOLVE_RELAXATION_BOUNDS[0] <= step <= SOLVE_RELAXATION_BOUNDS[1]
                   for step in fixed_solve_relaxation)
        ):
            raise ValueError("Fixed relaxation requires two coefficients within the trained interval")
        if solve_relaxation_target is not None and (
            not relax or solve_relaxation_target.shape != iq.shape or fixed_solve_relaxation is not None
            or known_noise is not None or known_action is not None or physics_off
            or gain_mode != "learned" or solve_gain_mode != "learned"
        ):
            raise ValueError("Relaxation supervision requires the learned native observation solve")
        scale = rms(iq)
        observed = iq / scale
        # The packet RMS contains the held-out sample, so the context predictor uses native IQ.
        context_signal = (self.signal_context(iq.detach())
                          if self.signal_context is not None and not context_off else None)
        normalized_context = context_signal / scale.detach() if context_signal is not None else None
        context_residual = observed - normalized_context if normalized_context is not None else None
        timing = self.timing(observed)
        threshold = cfg.get("timing_hard_threshold")
        if threshold is not None:
            hard_gate = (timing.gate >= threshold).to(timing.gate.dtype)
            # The forward operator uses a fixed discrete delay; training retains gate gradients.
            timing = timing._replace(gate=timing.gate + (hard_gate - timing.gate).detach())
        anchor = timing.advance(observed)
        repeat_peaks = 1 if single_repeat else self.repeat_peaks
        noise_window = None if periodic_noise_evidence else self.spectral_noise_window
        repeat = periodic_innovation(observed, peaks=repeat_peaks)
        coarse = anchor + cfg["coarse_limit"] * self.coarse(anchor)
        action = None
        if self.arm != "residual":
            receiver_options = {"context_off": True} if receiver_context_off else {}
            action = self.receive_action(anchor, coarse, timing, repeat, **receiver_options)
        def action_readout(receiver):
            signal = receiver.apply(reference / scale) * scale if reference is not None and receiver else None
            forward = adjoint = None
            if action_probe is not None:
                if receiver is None or action_probe.shape != iq.shape:
                    raise ValueError("Action probes require the same native coordinates as the input and receive action")
                forward = receiver.apply(action_probe)
                if probe_adjoint:
                    receiver_probe = action_probe if adjoint_action_probe is None else adjoint_action_probe
                    adjoint = receiver.adjoint(receiver_probe)
            return signal, forward, adjoint

        initial_action = action
        signal_prediction, probe_forward, probe_reverse = action_readout(action)
        if known_action is not None:
            # Replace only the solve operator. Later stages consume the updated state.
            solve_action = known_action
        else:
            solve_action = action
        physical_inverse = self.physical_inverse_ridge is not None
        base_weight = 1. / self.physical_inverse_ridge if physical_inverse else cfg["solve_strength"]
        precision = (observation_precision(observed, **cfg["precision"])
                     if action is not None and not physical_inverse else None)
        probe_solution = None
        if probe_observation is not None:
            if action_probe is None or probe_observation.shape != iq.shape or known_action is not None or physics_off:
                raise ValueError("The source probe solve requires a matched native probe and the learned receiver")
            # Under the exact action, the source probe is already a fixed point of the solve.
            probe_solution = proximal(action_probe, probe_observation, action,
                                      PROBE_SOLVE_STRENGTH, PROBE_SOLVE_STEPS, precision)
        state = coarse
        traces = []
        noise_errors, direction_errors, dose_errors = [], [], []
        gain_residual_errors, solve_direction_errors, relaxation_errors = [], [], []
        precision_errors, stability_errors = [], []
        joint_dose_errors = []
        variance = None
        carried_observation = observed
        refined_action = refinement_ratio = None
        for index, solve_only_action in enumerate(solve_only_actions):
            observation_offset = None
            if index == 1:
                original_repeat = repeat
                if self.second_stage_measurement == "carried":
                    observation_offset = (observed - carried_observation) * scale
                    observed = carried_observation
                    repeat = periodic_innovation(observed, peaks=repeat_peaks)
                    context_residual = observed - normalized_context if normalized_context is not None else None
                if self.refine_receive_action and not refine_action_off:
                    refine_anchor, refine_repeat = anchor, original_repeat
                    if self.refine_on_carried_observation and not reestimate_from_raw:
                        # Keep the packet scale and timing. The correction enters the solve separately.
                        refine_anchor = timing.advance(observed.detach())
                        refine_repeat = repeat.detach()
                    action = self.receive_action(refine_anchor, state.detach(), timing, refine_repeat, **receiver_options)
                    if known_action is None:
                        solve_action = action
                    if capture or reference is not None or action_probe is not None:
                        refined_action = RefinedActionRead(*action_readout(action), action.channel.rotation)
                    if capture:
                        refinement_ratio = power(action.apply(state) - initial_action.apply(state)).sqrt()
            projected = timing.apply(state) if action is None else action.apply(state)
            innovation = observed - projected
            spectral_evidence = None if noise_window is None else spectral_floor_evidence(observed, noise_window)
            noise_evidence = repeat if spectral_evidence is None else spectral_evidence
            features = self.stage.features(observed, projected, innovation, noise_evidence)
            if self.variance is not None and variance is None:
                variance = self.variance(features.mean(dim=-1)).sigmoid()
            weight = base_weight if variance is None else base_weight / (1. + 4. * variance)
            prior_edit = self.prior_delta(features, timing)
            if index == 1 and second_prior_fraction is not None:
                prior_edit = second_prior_fraction * prior_edit
            if index == 1 and second_prior_transform is not None:
                prior_edit = second_prior_transform(state, prior_edit, action)
            prior = state + prior_edit
            proposal, measurement = prior, observed
            direction = noise = edit = through = None
            innovation_edit = solve_weight = quadrature_edit = inphase_dose_match = inphase_fallback = None
            solve_relaxation = precision_read = stability_fraction = None
            equation = dose = post_correction = None
            stage_precision, log_band_variance = precision, None
            if self.arm in GAIN_ARMS and gain_mode != "off":
                if known_noise is None:
                    if self.stage.innovation_gain is None and precision_gain is None:
                        direction, noise = self.stage.noise(features, observed, innovation, gain_mode, noise_evidence)
                    else:
                        direction, noise, innovation_edit = self.stage.estimate_noise(
                            features, observed, innovation, gain_mode, noise_evidence,
                            use_innovation=not self.innovation_at_solve, context_residual=context_residual)
                    if signal_guard is not None:
                        noise = signal_guard(noise, projected)
                    if cfg.get("bound_noise_by_innovation", False) or (
                        index == 1 and self.second_stage_measurement is not None
                    ):
                        # Bound the correction by the observed residual in the same coordinates.
                        budget = (rms(innovation) - 1e-6).clamp_min(0.)
                        multiplier = (budget / rms(noise)).clamp(max=1.)
                        noise = noise * multiplier
                        if innovation_edit is not None:
                            innovation_edit = innovation_edit * multiplier
                else:
                    injected = known_noise[index] if isinstance(known_noise, tuple) else known_noise
                    noise = injected / scale
            if self.band_reliability is not None and not physics_off:
                disturbance = torch.zeros_like(observed) if noise is None else noise
                stage_precision, log_band_variance = self.band_reliability(
                    observed, innovation, disturbance, precision)
            if noise is not None:
                if self.arm == "prior":
                    edit = -action.adjoint(noise)
                    proposal = prior + edit
                else:
                    measurement = observed - noise
                    if noise_supervision is not None:
                        noise_errors.append(normal_equation_noise_error(noise, noise_supervision / scale, action, stage_precision))
                    if direction_supervision is not None:
                        direction_errors.append(normal_equation_direction_error(noise, direction_supervision / scale, action, stage_precision))
                    if dose_supervision is not None:
                        dose_errors.append(noise_dose_error(noise, dose_supervision / scale, action, stage_precision))
            if solve_action is None or physics_off:
                state = proposal
            else:
                apply_gain = (self.innovation_at_solve and gain_mode == "learned"
                              and solve_gain_mode != "off" and known_noise is None)
                learn_weight = adaptive and fixed_solve_weight is None
                learn_relaxation = relax and fixed_solve_relaxation is None
                residual = None
                if apply_gain or learn_weight or learn_relaxation or self.joint_update is not None:
                    origin = proposal if self.joint_update is None else state
                    prior_observation = (projected if self.joint_update is not None and solve_action is action
                                         else solve_action.apply(origin))
                    residual = measurement - prior_observation
                if apply_gain and precision_gain is not None:
                    context_remainder = (context_residual if context_residual is not None else innovation) - noise
                    template = remaining_precision(prior_observation, residual, context_remainder, stage_precision)
                    gamma = (torch.full_like(template.energy, min(PRECISION_GAIN_INITIAL, precision_gain.limit))
                             if solve_gain_mode == "fixed_precision_gain" else precision_gain(template.features))
                    geometry = cfg["precision_gain"]
                    if solve_gain_mode == "other_precision_geometry":
                        geometry = "scalar" if geometry == "directional" else "directional"
                    if gain_residual_target is not None:
                        target_noise = (observed - gain_residual_target / scale).detach()
                        precision_errors.append(precision_gain.calibration(template, target_noise - noise))
                        fixed_observed = observed.detach()
                        fixed_innovation = innovation.detach()
                        detached_features = self.stage.features(fixed_observed, projected.detach(),
                                                                fixed_innovation, repeat.detach())
                        _, aux_noise, _ = self.stage.estimate_noise(
                            detached_features, fixed_observed, fixed_innovation, gain_mode, repeat.detach(),
                            use_innovation=False, context_residual=context_residual.detach())
                        gain_residual_errors.append(delivered_disturbance_error(
                            -aux_noise, -target_noise, fixed_observed - prior_observation.detach(),
                            solve_action, stage_precision, weight, cfg["cg_steps"]))
                    stage_precision = template.operator(gamma, geometry)
                    if capture:
                        dose = gamma * template.energy
                        precision_read = PrecisionRead(gamma, dose / (1. + dose), template.weighted_template,
                                                       template.signal_projection)
                elif apply_gain:
                    if quadrature_head and (capture or solve_gain_mode == "inphase_equal"):
                        inphase = solve_gain_mode == "inphase_equal"
                        correction, component = gain_head.components(measurement, residual, inphase=inphase)
                        if inphase:
                            correction, inphase_dose_match, inphase_fallback = equal_inphase_edit(
                                correction, component, residual)
                        elif solve_gain_mode == "learned":
                            quadrature_edit = -component
                    else:
                        correction = gain_head(measurement, residual)
                    if signal_guard is not None:
                        correction = signal_guard(correction, prior_observation)
                    if gain_residual_target is not None:
                        target_signal = (gain_residual_target / scale).detach()
                        if gain_residual_space == "solve_total":
                            # Replay from fixed inputs so the auxiliary objective calibrates only the disturbance path.
                            fixed_observed = observed.detach()
                            fixed_projection = projected.detach()
                            fixed_innovation = innovation.detach()
                            detached = self.stage.features(fixed_observed, fixed_projection, fixed_innovation,
                                                           repeat.detach())
                            _, aux_noise, _ = self.stage.estimate_noise(
                                detached, fixed_observed, fixed_innovation, gain_mode, repeat.detach(),
                                use_innovation=False,
                                context_residual=None if normalized_context is None else fixed_observed - normalized_context)
                            baseline_residual = fixed_observed - prior_observation.detach()
                            if signal_guard is not None:
                                aux_noise = signal_guard(aux_noise, fixed_projection)
                            aux_gain = gain_head(fixed_observed - aux_noise, baseline_residual - aux_noise)
                            if signal_guard is not None:
                                aux_gain = signal_guard(aux_gain, prior_observation)
                            error = delivered_disturbance_error(
                                aux_gain - aux_noise, target_signal - fixed_observed, baseline_residual,
                                solve_action, stage_precision, weight, cfg["cg_steps"])
                        else:
                            # At fixed model inputs calibrate only the added observation gain.
                            target = target_signal - measurement.detach()
                            isolated = gain_head(measurement.detach(), residual.detach())
                            if signal_guard is not None:
                                isolated = signal_guard(isolated, prior_observation)
                            if gain_residual_space == "solve_gain":
                                error = delivered_disturbance_error(
                                    isolated, target, residual.detach(), solve_action, stage_precision,
                                    weight, cfg["cg_steps"])
                            elif gain_residual_space == "adjoint":
                                error = normal_equation_noise_error(
                                    isolated, target, solve_action, stage_precision, minimum_power=.01)
                            elif gain_residual_space == "paired_observation":
                                # The denominator belongs to the input view. Conditioning on it
                                # preserves the zero-mean property of the independent peer noise.
                                error = (power(isolated - target) / power(residual.detach()).clamp_min(.01)).mean()
                            else:
                                error = (power(isolated - target) / power(target).clamp_min(.01)).mean()
                        gain_residual_errors.append(error)
                    if solve_gain_mode == "fixed_rms":
                        sign = torch.where(real_fraction(correction, residual) < 0., -1., 1.)
                        correction = sign * power(correction).sqrt() / rms(residual) * residual
                    residual = residual + correction
                    # Keep diagnostics in the signed noise-subtraction convention.
                    innovation_edit = -correction
                if adaptive:
                    weight = (self.solve_strength_head(observed, prior_observation, residual, noise, proposal - state)
                              if learn_weight else torch.full_like(scale, fixed_solve_weight))
                    solve_weight = weight
                if solve_direction_target is not None:
                    solve_direction_errors.append(first_step_strength_error(
                        weight, residual, solve_direction_target / scale - proposal, solve_action, stage_precision))
                if self.joint_update is None:
                    solve_options = {} if residual is None else {"observation_residual": residual}
                    state = proximal(proposal, measurement, solve_action, weight, cfg["cg_steps"], stage_precision,
                                     **solve_options)
                else:
                    iteration_action = solve_action
                    physical = weight * solve_action.adjoint(apply_precision(residual, stage_precision))
                    rhs = prior_edit + physical
                    steps = cfg["cg_steps"]
                    diagonal = None
                    if not physical_inverse and (fixed_joint_stability or self.joint_update == "fixed"):
                        stability_fraction = torch.full_like(scale, JOINT_STABILITY_FIXED)
                        diagonal = stability_fraction.reciprocal() - 1.
                    elif self.joint_stability is not None:
                        local = self.joint_stability(prior_edit, physical, residual)
                        stability_fraction = F.interpolate(local, size=state.size(-1), mode="linear",
                                                           align_corners=False).squeeze(1)
                        diagonal = stability_fraction.reciprocal() - 1.
                        if joint_stability_target is not None:
                            with torch.no_grad():
                                undamped = solve_receive_increment(rhs, solve_action, weight, steps, stage_precision)
                                intended = joint_stability_target / scale - state
                            stability_errors.append(joint_stability_error(local, undamped, intended))
                    if self.joint_dose is not None:
                        measured_residual = measurement - prior_observation
                        measured_rhs = weight * solve_action.adjoint(apply_precision(measured_residual, stage_precision))
                        gain_rhs = physical - measured_rhs
                        if physical_inverse:
                            # Solve (I + beta A* A)x around the current CG starting point.
                            # The observation anchor follows the same corrected IQ as the adjoint.
                            anchor_weight = PHYSICAL_INVERSE_ANCHOR_RIDGE * weight
                            measured_rhs = measured_rhs + anchor_weight * timing.advance(measurement) - state
                            if apply_gain:
                                gain_rhs = gain_rhs + anchor_weight * timing.advance(correction)
                        learned_rhs = prior_edit + gain_rhs
                        features = self.joint_dose.features(innovation, observed - measurement, measured_residual,
                                                           measured_rhs, learned_rhs)
                        fixed_dose = fixed_doses[index]
                        dose = (self.joint_dose(features) if fixed_dose is None
                                else torch.full_like(scale, fixed_dose))
                        if joint_dose_reference is not None:
                            with torch.no_grad():
                                equation = JointEquation(state, prior_edit, physical, solve_action, weight,
                                                         steps, stage_precision, diagonal)
                                target, usable = joint_dose_target(equation, measured_rhs, learned_rhs,
                                                                  joint_dose_reference / scale - state)
                            calibrated = self.joint_dose(features.detach())
                            loss = F.smooth_l1_loss(calibrated, target, beta=.1, reduction="none")
                            joint_dose_errors.append((usable * loss).mean())
                        carry_measurement = index == 0 and self.second_stage_measurement == "carried"
                        if carry_measurement or post_correction_precision is not None or solve_only_action is not None:
                            corrected = measurement + dose * correction if apply_gain else measurement
                        if post_correction_precision is not None:
                            noise_ratio = post_correction_precision(observed, corrected, prior_observation)
                            ridge = PHYSICAL_INVERSE_ANCHOR_RIDGE + noise_ratio.detach()
                            if fixed_post_correction_ridge is not None:
                                ridge = torch.full_like(ridge, fixed_post_correction_ridge)
                            solve_weight = ridge.reciprocal()
                            # Reweight only receiver terms. The dose and prior term retain their reference scale.
                            ratio = solve_weight / weight
                            measured_rhs = ratio * (measured_rhs + state) - state
                            gain_rhs = ratio * gain_rhs
                            learned_rhs = prior_edit + gain_rhs
                            weight = solve_weight
                            if capture:
                                post_correction = PostCorrectionRead(corrected.detach() * scale.detach(), noise_ratio)
                        rhs = measured_rhs + dose * learned_rhs
                        if solve_only_action is not None:
                            # Keep the estimated action for the learned correction and its dose.
                            # Replace only the action in the equation solved for this corrected observation.
                            iteration_action = solve_only_action
                            innovation_at_solve = corrected - iteration_action.apply(state)
                            observation_rhs = (weight * iteration_action.adjoint(innovation_at_solve)
                                               + anchor_weight * timing.advance(corrected) - state)
                            rhs = observation_rhs + dose * prior_edit
                        elif capture_joint:
                            observation_rhs = measured_rhs + dose * gain_rhs
                        if carry_measurement:
                            # Preserve the observation term at the dose used by this solve.
                            carried_observation = corrected
                        if capture_joint:
                            equation = JointEquation(state, dose * prior_edit, observation_rhs,
                                                     iteration_action, weight, steps, stage_precision, diagonal)
                    elif capture_joint:
                        equation = JointEquation(state, prior_edit, physical, solve_action, weight,
                                                 steps, stage_precision, diagonal)
                    if joint_learned_transform is not None:
                        equation = JointEquation(state, prior_edit, physical, solve_action, weight,
                                                 steps, stage_precision, diagonal)
                        gain_rhs = weight * solve_action.adjoint(apply_precision(correction, stage_precision))
                        rhs = (physical - gain_rhs) + joint_learned_transform(equation, gain_rhs)
                    state = state + solve_receive_increment(rhs, iteration_action, weight, steps, stage_precision,
                                                           diagonal=diagonal)
                if relax:
                    delta = state - proposal
                    if learn_relaxation:
                        solve_relaxation = self.solve_relaxation_head(residual, delta, solve_action,
                                                                      observed - measurement)
                    else:
                        solve_relaxation = torch.full_like(scale, fixed_solve_relaxation[index])
                    if solve_relaxation_target is not None:
                        relaxation_errors.append(solve_relaxation_error(
                            solve_relaxation, delta, proposal, solve_relaxation_target / scale,
                            timing if cfg.get("observation_frame", False) else None))
                    if learn_relaxation or fixed_solve_relaxation[index] != 1.:
                        state = proposal + solve_relaxation * delta
                if transport and noise is not None and self.arm != "prior":
                    edit = -weight * solve_action.adjoint(apply_precision(noise, stage_precision))
                    if apply_gain and precision_gain is None:
                        edit = edit + weight * solve_action.adjoint(apply_precision(correction, stage_precision))
            if transport and edit is not None and not physics_off:
                unchanged = proximal(prior, observed, solve_action, weight, cfg["cg_steps"], stage_precision)
                delivered = state - unchanged
                effective = noise + innovation_edit if self.innovation_at_solve and innovation_edit is not None else noise
                through = torch.cat((rms(effective), rms(edit), rms(delivered), real_fraction(delivered, edit)), dim=-1)
            trajectory = (innovation * scale, prior * scale, state * scale) if capture else None
            traces.append(StageRead(None if direction is None else direction * scale,
                                    None if noise is None else noise * scale, through, trajectory, log_band_variance,
                                    None if innovation_edit is None else innovation_edit * scale, solve_weight,
                                    None if quadrature_edit is None else quadrature_edit * scale,
                                    inphase_dose_match, inphase_fallback, solve_relaxation, precision_read,
                                    stability_fraction, equation, dose, observation_offset, post_correction,
                                    repeat * scale if capture and repeat_peaks > 1 else None,
                                    spectral_evidence * scale if capture and spectral_evidence is not None else None))
        source_signal_solution = None
        if source_signal is not None:
            if (self.arm not in OBSERVATION_ARMS or source_signal.shape != iq.shape
                    or known_action is not None or known_noise is not None or gain_mode != "learned" or physics_off):
                raise ValueError("The source signal solve requires the learned native observation path")
            # Reuse the final proposal, but solve a separate source-only equation in canonical coordinates.
            source_prior = prior.detach() if detach_signal_prior else prior
            source_signal_solution = proximal(source_prior, source_signal / scale, action,
                                              PROBE_SOLVE_STRENGTH, PROBE_SOLVE_STEPS, stage_precision) * scale
        rotation = None if initial_action is None else initial_action.channel.rotation
        global_phase = None if initial_action is None else getattr(initial_action.channel, "global_phase", None)
        amplitude = None if initial_action is None else getattr(initial_action.channel, "receive_amplitude", None)
        normalizer = None if initial_action is None else getattr(initial_action.channel, "response_normalizer", None)
        restored = timing.apply(state) if cfg.get("observation_frame", False) else state
        noise_error = sum(noise_errors) / len(noise_errors) if noise_errors else None
        direction_error = sum(direction_errors) / len(direction_errors) if direction_errors else None
        dose_error = sum(dose_errors) / len(dose_errors) if dose_errors else None
        gain_error = sum(gain_residual_errors) / len(gain_residual_errors) if gain_residual_errors else None
        solve_error = sum(solve_direction_errors) / len(solve_direction_errors) if solve_direction_errors else None
        relaxation_error = sum(relaxation_errors) / len(relaxation_errors) if relaxation_errors else None
        precision_error = sum(precision_errors) / len(precision_errors) if precision_errors else None
        stability_error = sum(stability_errors) / len(stability_errors) if stability_errors else None
        joint_dose_error = sum(joint_dose_errors) / len(joint_dose_errors) if joint_dose_errors else None
        return Restoration(restored * scale, coarse * scale, tuple(traces), signal_prediction, timing.logit, variance,
                           rotation, global_phase, noise_error, amplitude, normalizer, probe_forward, probe_reverse,
                           direction_error, dose_error, probe_solution, source_signal_solution, gain_error, solve_error,
                           context_signal, timing if capture else None, relaxation_error, precision_error, stability_error,
                           joint_dose_error, refined_action, refinement_ratio)

    def forward(self, iq):
        complex_input = iq.is_complex()
        if (complex_input and iq.ndim != 2) or (not complex_input and (iq.ndim != 3 or iq.shape[1] != 2)):
            raise ValueError("Expected complex [B,T] or real [B,2,T] IQ")
        wave = self._restore(iq if complex_input else unpack(iq)).restored
        return wave if complex_input else channels(wave)


def load_observation_restorer(path, device="cpu"):
    payload = torch.load(path, weights_only=True, map_location=device)
    model = ObservationGainRestorer(payload["recipe"]["model"], payload["arm"]).to(device)
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.eval().requires_grad_(False)
