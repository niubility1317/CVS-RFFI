"""Same-graph IQ restoration with overlapping spectral evidence and two MAP updates."""

from types import SimpleNamespace
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .factorized_iq_restore import (
    ConvStack, ReceiveAction, TAPS, as_complex, blocks, carrier_frame, iq, power, real_dot, shape,
)
from .source_pair_consistency_model import no_wrap_advance, soft_clip
from .supported_iq_model import CONTEXT, TAIL, TailForecast, frame_masks


ARMS = ("overlap_fixed_observation", "overlap_innovation_observation")
GAIN_ARMS = ("pyramid_observed_phase", "pyramid_innovation_phase")
WINDOW = 256
HOP = WINDOW // 2


class Frames:
    """Isometric overlapping analysis with zero extension and its real adjoint."""

    def __init__(self, y, width=WINDOW):
        self.n = y.shape[-1]
        self.width = width
        self.hop = width // 2
        t = torch.arange(width, device=y.device, dtype=y.real.dtype)
        self.window = ((t + .5) * (torch.pi / width)).sin()
        self.index = torch.arange(self.n + 2 * self.hop, device=y.device).unfold(0, width, self.hop).flatten()

    def analysis(self, y):
        padded = F.pad(y, (self.hop, self.hop))
        return torch.fft.fft(padded.unfold(-1, self.width, self.hop) * self.window, norm="ortho")

    def adjoint(self, freq):
        chunk = (torch.fft.ifft(freq, norm="ortho") * self.window).flatten(1)
        padded = chunk.new_zeros(len(freq), self.n + 2 * self.hop)
        return padded.scatter_add(1, self.index.expand_as(chunk), chunk)[:, self.hop:-self.hop]


class SpectralGain(nn.Module):
    def __init__(self, channels=4):
        super().__init__()
        self.match = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 16))
        self.gain = ConvStack(11, channels, (1, 3, 9, 21), spectral=True)

    def estimate(self, frames, observed, guide):
        f, g = frames.analysis(observed), frames.analysis(guide)
        p, q = f.abs().square(), g.abs().square()
        floor = (p.median(-1, keepdim=True).values / .69314718).clamp_min(.0003)
        local = (p / floor).log1p()
        guide_level = (q / floor).log1p()
        envelope = F.adaptive_avg_pool1d(local, 16)
        token = F.normalize(self.match(envelope - envelope.mean(-1, keepdim=True)), dim=-1)
        reliability = local.amax(-1) - local.mean(-1)
        attention = (6 * (token @ token.transpose(1, 2)) + .25 * reliability[:, None]).softmax(-1)
        pooled = attention @ local
        variation = (attention @ local.square() - pooled.square()).clamp_min(0.)
        unit = f / (p + .05 * floor).sqrt()
        cross = f.conj() * g / (p + q + floor)
        relative = (f - g) / (p + q + floor).sqrt()
        features = torch.stack((local, guide_level, pooled, variation.log1p(), cross.real,
                                cross.imag, relative.real, relative.imag, unit.real, unit.imag,
                                floor.log().expand_as(local)), 2)
        logits = self.gain(features.flatten(0, 1)).unflatten(0, f.shape[:2])
        return f, g, floor, logits

    def forward(self, frames, observed, guide):
        f, _, floor, logits = self.estimate(frames, observed, guide)
        a, u, v, uncertainty = logits.unbind(2)
        # A signed real gain preserves phase. A separate bounded innovation can change it.
        residual = .85 * a.tanh() * f + .55 * torch.complex(u.tanh(), v.tanh()) * floor.sqrt()
        return frames.adjoint(residual), uncertainty


class PyramidGuide(nn.Module):
    """Create an observation-domain estimate from sample, local, and packet context."""

    def __init__(self):
        super().__init__()
        self.resolutions = nn.ModuleList(ConvStack(8, 8, (1, 4, 16)) for _ in range(3))
        self.merge = ConvStack(24, 2, (1, 4, 16, 48))

    def forward(self, features):
        length = features.shape[-1]
        scales = []
        for stride, branch in zip((1, 4, 16), self.resolutions, strict=True):
            pooled = features if stride == 1 else F.avg_pool1d(features, stride)
            latent = branch(pooled)
            scales.append(latent if stride == 1 else F.interpolate(latent, size=length, mode="linear",
                                                                       align_corners=False))
        return as_complex(self.merge(torch.cat(scales, 1)).tanh())


class SignedInnovationGain(SpectralGain):
    def __init__(self):
        super().__init__(channels=2)

    def forward(self, frames, observed, guide, *, innovation_phase, quadratic=True):
        rotation = carrier_frame(observed) if quadratic else observed.new_ones((1, 1, 1))
        y = (blocks(observed) * rotation).flatten(-2)
        z = (blocks(guide) * rotation).flatten(-2)
        f, g, _, logits = self.estimate(frames, y, z)
        gain, uncertainty = logits.unbind(2)
        innovation = f - g
        signed_dose = .8 * gain.tanh() * innovation.abs()
        observed_edit = frames.adjoint(signed_dose * torch.polar(torch.ones_like(gain), f.angle()))
        innovation_edit = frames.adjoint(signed_dose * torch.polar(torch.ones_like(gain), innovation.angle()))
        # Overlap can change the synthesized energy. Match the budget again after synthesis.
        current = power(observed_edit)
        budget = power(innovation_edit)
        factor = (budget.clamp_min(1e-10) / current.clamp_min(1e-10)).sqrt()
        supported = (current > 1e-10) & (budget > 1e-10)
        observed_edit = torch.where(supported, factor * observed_edit, innovation_edit)
        chosen, other = (innovation_edit, observed_edit) if innovation_phase else (observed_edit, innovation_edit)
        effect = (blocks(chosen) * rotation.conj()).flatten(-2)
        alternative = (blocks(other) * rotation.conj()).flatten(-2)
        return observed - guide - effect, uncertainty, alternative - effect


class Readout(NamedTuple):
    final: torch.Tensor
    measured: torch.Tensor
    raw: SimpleNamespace
    first_measurement: torch.Tensor
    stages: tuple
    coarse: torch.Tensor
    delay_logit: torch.Tensor
    activity: torch.Tensor
    noise_level: torch.Tensor
    support: torch.Tensor
    tail: torch.Tensor
    dispersion: torch.Tensor
    unguarded: torch.Tensor
    guide: torch.Tensor
    counterfactual: torch.Tensor | None
    framing: tuple | None


def solve(frames, action, target, anchor, regularizer, precision, capture, support, rotation=None, *, steps=2):
    def weight(x):
        value = capture * x
        if rotation is None:
            return capture * frames.adjoint(precision * frames.analysis(value))
        return capture * rotation.conj() * frames.adjoint(precision * frames.analysis(rotation * value))

    def normal(delta):
        return support * action.adjoint(weight(action.apply(support * delta))) + regularizer * delta

    rhs = support * action.adjoint(weight(target - action.apply(anchor)))
    r = p = rhs
    rr = power(r)
    correction = torch.zeros_like(anchor)
    for _ in range(steps):
        np = normal(p)
        a = rr / real_dot(p, np).clamp_min(1e-11)
        correction = correction + a * p
        r = r - a * np
        next_rr = power(r)
        p = r + next_rr / rr.clamp_min(1e-11) * p
        rr = next_rr
    return anchor + support * correction


class OverlapRestorer(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS + GAIN_ARMS:
            raise ValueError("Unknown overlapping evidence configuration")
        self.arm = arm
        self.signed_innovation = arm in GAIN_ARMS
        self.coarse_guide = PyramidGuide() if self.signed_innovation else ConvStack(8, 2, (1, 4, 16, 48))
        self.first_gain = SignedInnovationGain() if self.signed_innovation else SpectralGain()
        self.second_gain = SpectralGain()
        self.estimator = nn.Sequential(nn.Linear(23, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU())
        self.geometry = nn.Linear(96, 7)
        self.fir = nn.Linear(96, 2 * TAPS)
        self.analog = ConvStack(8, 4, (1, 6, 24, 72))
        self.priors = nn.ModuleList(ConvStack(8, 2, (1, 4, 16, 48)) for _ in range(2))
        self.tail_forecast = TailForecast()
        self.trust = nn.Sequential(nn.Linear(96 + 6, 64), nn.SiLU(), nn.Linear(64, 1))

    def first_evidence(self, frames, y, pair, supervision=None):
        if self.signed_innovation:
            guide = y + .9 * self.coarse_guide(pair)
            correction, noise_level, alternative = self.first_gain(
                frames, y, guide, innovation_phase=self.arm == GAIN_ARMS[1])
        else:
            guide = y + .30 * as_complex(self.coarse_guide(pair).tanh())
            correction, noise_level = self.first_gain(frames, y, guide)
            alternative = None
        return guide, correction, noise_level, alternative, None

    def second_evidence(self, frames, observed, guide, framing):
        update, uncertainty = self.second_gain(frames, observed, guide)
        return update, uncertainty, None

    def forward(self, received, *, details=False, supervision=None):
        if received.ndim != 2 or not received.is_complex() or received.shape[-1] % WINDOW:
            raise ValueError("Expected a native complex grid divisible by the analysis window")
        scale = power(received).clamp_min(1e-12).sqrt()
        y = received / scale
        frames = Frames(y)
        lag1 = F.pad(y[:, 1:] * y[:, :-1].conj(), (1, 0))
        lag8 = F.pad(y[:, 8:] * y[:, :-8].conj(), (8, 0))
        pair = torch.cat((iq(y), iq(lag1), iq(lag8), iq(y.square())), 1)
        guide, correction, noise_level, alternative, framing = self.first_evidence(frames, y, pair, supervision)
        early = y[:, :TAIL]
        later = y[:, TAIL:2 * TAIL]
        stats = self.estimator(torch.cat((
            pair.mean(-1), pair.square().mean(-1).add(1e-9).sqrt(),
            power(early), power(later), real_dot(early.flip(-1), later),
            power(correction), power(guide - y), noise_level.mean((1, 2))[:, None],
            power(y[:, -TAIL:]),
        ), -1))
        timing, activity, lam1, lam2, phase, coarse_strength, extra_strength = self.geometry(stats).split(1, -1)
        strength = activity.sigmoid()
        first = y - strength * correction
        counterfactual = None if alternative is None else first + strength * alternative

        probability = timing.sigmoid()
        delay = (probability >= .5).to(probability)
        delay = delay + (probability - probability.detach())
        capture, support = frame_masks(y, delay)
        # Positive weights on the measured lattice preserve the SPD normal equation.
        capture = torch.where(capture > 0, capture.clamp_min(.0001).sqrt(), capture)
        h1, h2 = (.12 * self.fir(stats).tanh()).chunk(2, -1)
        impulse = F.one_hot(torch.zeros(len(y), dtype=torch.long, device=y.device), TAPS).to(y.real.dtype)
        tap = torch.complex(h1 + (1 - delay) * impulse + delay * impulse.roll(TAIL, -1), h2)
        u, v, a, b = self.analog(torch.cat((iq(y), iq(first), iq(lag1), iq(lag8)), 1)).unbind(1)
        action = ReceiveAction(tap, torch.polar((.8 * u.tanh()).exp(), 2.8 * phase.tanh() + .8 * v.tanh()),
                               .25 * torch.complex(a.tanh(), b.tanh()))

        def align(z):
            return (1 - delay) * z + delay * no_wrap_advance(z, TAIL)

        coarse = align(first + .16 * strength * coarse_strength.sigmoid() * (guide - y))
        end = torch.full((len(y),), y.shape[-1] - TAIL, device=y.device, dtype=torch.long)
        tail, dispersion = self.tail_forecast(coarse, end)
        coarse = support * coarse + (1 - support) * F.pad(tail * (-dispersion).sigmoid(), (y.shape[-1] - TAIL, 0))

        def prior(index, x, z):
            mismatch = z - action.apply(x)
            adjoint = action.adjoint(capture.square() * mismatch)
            features = torch.cat((iq(x), iq(align(z)), iq(align(mismatch)), iq(adjoint)), 1)
            return x + .24 * strength * as_complex(self.priors[index](features).tanh())

        precision = (-noise_level.clamp(-3., 3.)).exp()
        stage1 = solve(frames, action, first, prior(0, coarse, first), .08 + .72 * lam1.sigmoid(),
                       precision, capture, support, None if framing is None else framing[0])
        # Estimate the remaining measurement error against the first physically consistent solution.
        proposal, later_noise, second_rotation = self.second_evidence(frames, first, action.apply(stage1), framing)
        extra = strength * soft_clip(proposal, .6 * power(y - first).clamp_min(1e-12).sqrt() + .004)
        revised = first - extra_strength.sigmoid() * extra
        target = revised if self.arm == ARMS[1] else first
        metric = (-later_noise.clamp(-3., 3.)).exp()
        stage2 = solve(frames, action, target, prior(1, stage1, target), .08 + .72 * lam2.sigmoid(),
                       metric, capture, support, second_rotation)

        native_edit = action.apply(stage2) - target
        axis = target / target.abs().clamp_min(1e-6)
        native_edit = .24 * native_edit + .76 * (native_edit * axis.conj()).real * axis
        latent_edit = support * (stage2 - align(target))
        adaptive = torch.cat((stats, power(y - first), power(extra), power(native_edit),
                              power(latent_edit), real_dot(native_edit, y - target), probability), -1)
        confidence = self.trust(adaptive).sigmoid()
        measured = revised
        anchor = align(measured) + (1 - support) * coarse
        movement = (1 - delay) * soft_clip(native_edit, .35 * power(y - first).clamp_min(1e-12).sqrt() + .01)
        movement = movement + delay * soft_clip(latent_edit, .25 + .65 * power(y - first).clamp_min(1e-12).sqrt())
        final = anchor + confidence * movement
        if details:
            return Readout(final, measured, SimpleNamespace(scale=scale, action=action), first,
                           (stage1, stage2), coarse, timing, strength, noise_level, support, tail, dispersion,
                           anchor + movement, guide, counterfactual, framing)
        return final * scale


def detail_cost(output, truth):
    cost = 0.
    for lag in (1, 4, 16):
        candidate = output[:, lag:] * output[:, :-lag].conj()
        target = truth[:, lag:] * truth[:, :-lag].conj()
        cost = cost + (candidate - target).abs().mean(-1, keepdim=True) / (.10 + power(truth))
    return cost / 3.


def readout_loss(model, result, observed, clean, reference, signal, active, probes, ends, *, delay_target):
    level = result.raw.scale
    y, x, ref, s = (a / level for a in (observed, clean, reference, signal))
    disturbed = active[:, None].to(y.real.dtype)
    timing = delay_target[:, None].to(y.real.dtype)
    target = s + timing * (x - s)
    n = y - s
    denom = .045 + power(n)
    p, forward, adjoint = probes
    action = result.raw.action
    fit = power(result.final - target) + .15 * shape(result.final, target)
    fit = fit + .23 * detail_cost(result.final, target)
    observation = ((power(result.measured - s) + .58 * power(result.first_measurement - s)) / denom
                   + .17 * detail_cost(result.measured, s))
    if model.signed_innovation:
        observation = observation + .35 * power(result.guide - s) / denom
        observation = observation + .14 * detail_cost(result.guide, s)
    penalty = F.relu(power(result.final - target) - power(result.unguarded - target).detach())
    # Enforce alignment of each edit with the exact error and penalize edits that worsen the base IQ.
    for value in (result.first_measurement, result.measured):
        d = y - value
        penalty = penalty + F.relu(power(d) - 2 * real_dot(d, n)) / denom
    early = (.32 * (power(result.coarse - ref)) +
             .23 * sum(power(z - ref) for z in result.stages)) / (.18 + power(ref))
    timing_loss = F.binary_cross_entropy_with_logits(result.delay_logit, timing, reduction="none")
    status = (result.activity - power(n) / (.025 + power(n))).square()
    op = power(action.apply(ref) - s) + disturbed * (
        power(action.apply(p) - forward) / (.06 + power(forward)) +
        power(action.adjoint(p) - adjoint) / (.06 + power(adjoint))
    )
    frames = Frames(y)
    noise_coordinates = n if result.framing is None else n * result.framing[0]
    actual_noise = frames.analysis(noise_coordinates).abs().square()
    variance = F.smooth_l1_loss(result.noise_level, (actual_noise + .03).log().clamp(-5., 3.),
                                reduction="none").mean((1, 2))[:, None]
    lookup = ends[:, None] + torch.arange(TAIL, device=y.device)
    forecast, spread = model.tail_forecast(ref, ends)
    tails = .14 * power(forecast - ref.gather(-1, lookup)) * (-spread).exp() + .02 * spread
    tails = tails + .12 * timing * power(result.tail - ref[:, -TAIL:])
    clean_guard = (1. - disturbed) * (power(result.final - y) + power(result.measured - y))
    return (fit + .67 * observation + .21 * penalty + .32 * early + .46 * timing_loss
            + .12 * status + .23 * op + .035 * variance + tails + 1.3 * clean_guard).mean()


def training_loss(model, observed, _second, clean, reference, signal, active, p, ap, ah, ends, *, delay_target):
    out = model(observed, details=True)
    return readout_loss(model, out, observed, clean, reference, signal, active, (p, ap, ah), ends,
                        delay_target=delay_target)
