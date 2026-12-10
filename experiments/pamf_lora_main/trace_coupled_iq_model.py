"""Fit an IQ-only receive operator whose phase is shared by forward and adjoint solves."""

from types import SimpleNamespace
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .factorized_iq_restore import ConvStack, as_complex, iq, power, real_dot, reflect
from .overlap_innovation_iq_model import Frames, PyramidGuide, SignedInnovationGain, detail_cost
from .overlap_innovation_iq_model import solve
from .phase_trajectory_iq_model import RepeatedPhaseFrame, rotation_from_rate, trajectory_loss
from .source_pair_consistency_model import no_wrap_advance, soft_clip
from .supported_iq_model import TAIL, TailForecast, frame_masks


ARMS = ("trace_stationary", "trace_timevarying")
TAPS = 96
PREVIEW = 24


class ReceiverAction:
    """Signed FIR, reflected left context, zero-extension right context."""

    def __init__(self, tap, main, image):
        self.n = main.shape[-1]
        self.prefix = tap.shape[-1] - 1
        grid = torch.arange(PREVIEW - self.prefix, self.n + PREVIEW, device=tap.device)
        self.indices = reflect(grid, self.n)
        self.valid = grid < self.n
        self.size = 2 * self.n
        self.response = torch.fft.fft(tap, n=self.size)
        self.main, self.image = main, image

    def apply(self, x):
        extended = x.index_select(-1, self.indices) * self.valid
        z = torch.fft.ifft(torch.fft.fft(extended, n=self.size) * self.response)
        z = z[:, self.prefix:self.prefix + self.n]
        return self.main * z + self.image * z.conj()

    def adjoint(self, y):
        z = self.main.conj() * y + self.image * y.conj()
        z = torch.fft.ifft(torch.fft.fft(F.pad(z, (self.prefix, 0)), n=self.size)
                           * self.response.conj())[:, :self.n + self.prefix]
        return torch.zeros_like(y).scatter_add(1, self.indices.expand_as(z), z * self.valid)


class ReceiverMixture(NamedTuple):
    primary: ReceiverAction
    secondary: ReceiverAction
    profile: torch.Tensor

    def apply(self, x):
        return self.primary.apply(x) + self.profile * self.secondary.apply(x)

    def adjoint(self, y):
        return self.primary.adjoint(y) + self.secondary.adjoint(self.profile * y)


class State(NamedTuple):
    final: torch.Tensor
    measured: torch.Tensor
    raw: SimpleNamespace
    first_measurement: torch.Tensor
    unguarded: torch.Tensor
    initial: torch.Tensor
    inverse: torch.Tensor
    delay_logit: torch.Tensor
    activity: torch.Tensor
    precision_log: torch.Tensor
    framing: tuple
    tail: torch.Tensor
    mask: torch.Tensor


class TraceRestorer(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unknown trace-coupled architecture")
        self.arm = arm
        self.framer = RepeatedPhaseFrame()
        self.guide = PyramidGuide()
        self.gain = SignedInnovationGain()
        self.receive = ConvStack(8, 12, (1, 4, 16, 48))
        self.coarse = ConvStack(8, 2, (1, 4, 16, 48))
        controls = 5 + 2 * TAPS + (2 * TAPS if arm == ARMS[1] else 0)
        self.summary = nn.Sequential(nn.Linear(29, 96), nn.SiLU(), nn.Linear(96, controls))
        self.tail_model = TailForecast()
        self.write = ConvStack(8, 2, (1, 4, 16, 48))
        if arm == ARMS[1]:
            self.variation = nn.Conv1d(12, 1, 3, padding=1)

    @staticmethod
    def features(z):
        a = F.pad(z[:, 1:] * z[:, :-1].conj(), (1, 0))
        b = F.pad(z[:, 8:] * z[:, :-8].conj(), (8, 0))
        return torch.cat((iq(z), iq(a), iq(b), iq(z.square())), 1)

    def observation_noise(self, frames, y, base):
        guide = y + .70 * self.guide(base)
        noise, log, _ = self.gain(frames, y, guide, innovation_phase=True, quadratic=False)
        return noise, log, None

    def invert(self, frames, action, measurement, anchor, ridge, precision, capture, support):
        inverse = solve(frames, action, measurement, anchor, ridge, precision, capture, support, steps=4)
        return inverse, None

    def writeback(self, measurement, error, filled, inverse, delay, support, bound):
        tangent = error - ((error * measurement.conj()).real
                           / measurement.abs().square().clamp_min(1e-6)) * measurement
        observation_delta = soft_clip(-error + .65 * tangent, bound)
        canonical_delta = soft_clip(inverse - filled, .35 + .75 * bound)
        gains = self.write(torch.cat((iq(measurement), iq(error), iq(filled), iq(inverse - filled)), 1)).sigmoid()
        observation = measurement + gains[:, 0] * observation_delta
        canonical = filled + gains[:, 1] * canonical_delta
        final = (1 - delay) * observation + delay * canonical
        envelope = (1 - delay) * (measurement + observation_delta) + delay * (filled + canonical_delta)
        return final, envelope, None

    def readout(self, action, measurement, anchor, filled, inverse, delay, support, bound):
        error = measurement - action.apply(inverse)
        return self.writeback(measurement, error, filled, inverse, delay, support, bound)

    def receiver_rotation(self, rate, length):
        return rotation_from_rate(rate, length)

    def forward(self, received, *, details=False):
        if received.ndim != 2 or not received.is_complex() or received.shape[-1] % 256:
            raise ValueError("Expected complex native IQ divisible by the analysis frame")
        scale = power(received).clamp_min(1e-12).sqrt()
        y = received / scale
        frames = Frames(y)
        rate, coherence = self.framer(y)
        rotation = self.receiver_rotation(rate, y.shape[-1])
        base = self.features(y)
        noise, noise_log, front = self.observation_noise(frames, y, base)
        spatial = self.receive(base)
        demodulated = y * rotation
        prefix = demodulated[:, :TAIL].flip(-1)
        # Reflection excludes the edge sample itself at the left of the captured aperture.
        following = demodulated[:, TAIL + 1:2 * TAIL + 1]
        correlation = ((prefix.conj() * following).mean(-1, keepdim=True)
                       / (power(prefix) * power(following)).clamp_min(1e-10).sqrt())
        stats = torch.cat((spatial.mean(-1), spatial.square().mean(-1).add(1e-8).sqrt(),
                           correlation.real, correlation.imag, power(prefix), power(following),
                           power(noise)), -1)
        control = self.summary(stats)
        clock, activity, ridge, main_gain, strength = control[:, :5].split(1, -1)
        delay_prob = clock.sigmoid()
        delay = (delay_prob >= .5).to(delay_prob) + (delay_prob - delay_prob.detach())
        noise_trust = activity.sigmoid()
        measurement = y - noise_trust * noise

        idx = torch.arange(TAPS, device=y.device)[None] - PREVIEW
        pulse = (1 - delay) * (idx == 0) + delay * (idx == TAIL)
        kernel = .12 * control[:, 5:5 + 2 * TAPS].reshape(len(y), 2, TAPS).tanh()
        fir = as_complex(kernel) + pulse
        local = F.interpolate(F.avg_pool1d(spatial[:, :3], 32), size=y.shape[-1],
                              mode="linear", align_corners=False)
        log_amp, image_real, image_imag = local.unbind(1)
        main = (.8 * main_gain.tanh() + .25 * log_amp.tanh()).exp() * rotation.conj()
        # The effective image/main ratio absorbs pre-compensation quadrature mismatch.
        image = main * .24 * torch.complex(image_real.tanh(), image_imag.tanh())
        action = ReceiverAction(fir, main, image)
        if self.arm == ARMS[1]:
            extra = .12 * control[:, 5 + 2 * TAPS:].reshape(len(y), 2, TAPS).tanh()
            profile = self.variation(F.avg_pool1d(spatial, 64)).tanh()
            profile = F.interpolate(profile, size=y.shape[-1], mode="linear", align_corners=False)[:, 0]
            profile = profile - profile.mean(-1, keepdim=True)
            action = ReceiverMixture(action, ReceiverAction(as_complex(extra), main, image), profile)

        capture, support = frame_masks(y, delay)
        advanced = (1 - delay) * measurement + delay * no_wrap_advance(measurement, TAIL)
        end = torch.full((len(y),), y.shape[-1] - TAIL, dtype=torch.long, device=y.device)
        tail, dispersion = self.tail_model(advanced, end)
        filled = advanced + (1 - support) * F.pad(tail * (-dispersion).sigmoid(), (y.shape[-1] - TAIL, 0))
        anchor = filled + .16 * strength.sigmoid() * support * as_complex(self.coarse(self.features(filled)).tanh())
        precision = (-noise_log.clamp(-3., 3.)).exp()
        inverse, solver = self.invert(frames, action, measurement, anchor, .025 + .8 * ridge.sigmoid(),
                                      precision, capture, support)
        bound = .015 + .65 * power(noise_trust * noise).clamp_min(1e-10).sqrt()
        final, envelope, write = self.readout(action, measurement, anchor, filled, inverse, delay, support, bound)
        if details:
            raw = SimpleNamespace(scale=scale, action=action, write=write, front=front, solver=solver)
            return State(final, measurement, raw, measurement,
                         envelope, anchor, inverse, clock, noise_trust, noise_log,
                         (rotation, rate, coherence), tail, support)
        return final * scale


def trace_loss(model, state, observed, _clean, reference, signal, active, probes, ends, *,
               delay_target, phase_rate, canonical_output=False, output_target=None):
    level = state.raw.scale
    y, ref, s = (a / level for a in (observed, reference, signal))
    active_weight = active[:, None].to(y.real.dtype)
    visibility = delay_target[:, None].to(y.real.dtype)
    expected = ref if canonical_output else s + visibility * (ref - s)
    if output_target is not None:
        expected = output_target
    noise = y - s
    update = y - state.measured
    noise_energy = power(noise)
    direction = real_dot(update, noise) / noise_energy.clamp_min(1e-8)
    orthogonal = power(update - direction * noise)
    observation = (power(state.measured - s) + .32 * orthogonal) / (.012 + noise_energy)
    # Fit the actual real-linear action in the same reference gauge as the paired probes.
    action = state.raw.action
    p, ap, ahp = probes
    waveform = power(action.apply(ref) - s) / (.08 + power(s))
    probe = (power(action.apply(p) - ap) / (.06 + power(ap))
             + power(action.adjoint(p) - ahp) / (.06 + power(ahp)))
    physical = waveform + .5 * active_weight * probe
    supported = frame_masks(y, visibility)[1]
    inversion = power(supported * (state.inverse - ref)) / (.12 + power(ref))
    final = power(state.final - expected) + .28 * detail_cost(state.final, expected)
    clean_guard = (1 - active_weight) * (power(state.final - y) + power(state.measured - y))
    timing = F.binary_cross_entropy_with_logits(state.delay_logit, visibility, reduction="none")
    status = (state.activity - noise_energy / (.025 + noise_energy)).square()
    freq_power = Frames(y).analysis(noise).abs().square()
    uncertainty = F.smooth_l1_loss(state.precision_log, (freq_power + .03).log().clamp(-5., 3.),
                                   reduction="none").mean((1, 2))[:, None]
    end_index = ends[:, None] + torch.arange(TAIL, device=y.device)
    forecast, spread = model.tail_model(ref, ends)
    forecast_loss = power(forecast - ref.gather(-1, end_index)) * (-spread).exp() + .12 * spread
    tails = .10 * forecast_loss + .12 * visibility * power(state.tail - ref[:, -TAIL:])
    result = (final + .76 * observation + .34 * physical + .24 * inversion + .58 * timing
              + .10 * status + .04 * uncertainty + tails + 1.35 * clean_guard)
    return result.mean() + trajectory_loss(state.framing, phase_rate, active)


def training_loss(model, y, _second, clean, reference, signal, active, p, ap, ah, ends, **labels):
    return trace_loss(model, model(y, details=True), y, clean, reference, signal, active, (p, ap, ah), ends, **labels)
