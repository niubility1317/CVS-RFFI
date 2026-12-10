"""Source-only aperture-aware receiver inversion and constrained spectral gain."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .factorized_iq_restore import (
    ConvStack, ReceiveAction, TAPS, as_complex, blocks, carrier_frame, iq,
    power, real_dot, shape, shift, spectrum, unframe,
)


BASE_ARMS = ("masked_inverse", "protected_gain", "counterfactual_route")
DIRECTION_ARMS = ("equal_dose_local", "equal_dose_fingerprint")
ARMS = BASE_ARMS + DIRECTION_ARMS
TAIL = 24
CONTEXT = 64
HIDDEN = 64


class Readouts(NamedTuple):
    final: torch.Tensor
    measurement: torch.Tensor
    before_direction: torch.Tensor
    carrier: torch.Tensor
    coarse: torch.Tensor
    states: tuple
    action: ReceiveAction
    scale: torch.Tensor
    delayed: torch.Tensor
    activity: torch.Tensor
    window: torch.Tensor
    tail: torch.Tensor
    log_spread: torch.Tensor
    costs: torch.Tensor
    candidates: tuple


def frame_masks(y, gate):
    t = torch.arange(y.shape[-1], device=y.device)[None]
    measured = 1 - gate * (t < TAIL)
    latent = 1 - gate * (t >= y.shape[-1] - TAIL)
    return measured, latent


def solve(action, target, anchor, prior, variance, weights, support, frequency, rotation):
    """Solve in an update subspace; K* P K uses matched time and spectral adjoints."""
    def measure(x):
        positive = weights > 0
        w = torch.where(positive, weights, torch.ones_like(weights)).sqrt() * positive
        y = w * x
        return w * unframe(frequency * spectrum(y, rotation), rotation)

    def normal(x):
        q = support * x
        return support * action.adjoint(measure(action.apply(q))) + variance * x

    res = support * (action.adjoint(measure(target - action.apply(anchor))) + variance * (prior - anchor))
    p = res
    rr = power(res)
    change = torch.zeros_like(anchor)
    for _ in range(2):
        norm = normal(p)
        alpha = rr / real_dot(p, norm).clamp_min(1e-11)
        change = change + alpha * p
        res = res - alpha * norm
        new_rr = power(res)
        p = res + new_rr / rr.clamp_min(1e-11) * p
        rr = new_rr
    return anchor + support * change


class TailForecast(nn.Module):
    """Forecast only from samples before the boundary, with separately learned dispersion."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(2 * CONTEXT, 128), nn.SiLU(), nn.Linear(128, 128),
                                     nn.SiLU(), nn.Linear(128, 2 * TAIL + 1))

    def forward(self, observed, end):
        ids = end[:, None] - CONTEXT + torch.arange(CONTEXT, device=observed.device)[None]
        last = observed.gather(-1, ids)
        level = power(last).clamp_min(.01).sqrt()
        feature = iq(last / level).flatten(1)
        pred = self.network(feature)
        prediction = as_complex(pred[:, :2 * TAIL].unflatten(1, (2, TAIL))) * level
        return prediction, pred[:, -1:].clamp(-4., 2.)


class SupportedRestorer(nn.Module):
    def __init__(self, arm, delay):
        super().__init__()
        if arm not in ARMS or delay not in (0, 24):
            raise ValueError("Unknown arm or native capture aperture")
        self.arm = arm
        self.delay = delay
        self.temporal = ConvStack(8, 4, (1, 4, 16, 48))
        self.spectral = ConvStack(10, 4, (1, 5, 13), spectral=True)
        self.summary = nn.Sequential(nn.Linear(18, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, HIDDEN), nn.SiLU())
        self.geometry = nn.Linear(HIDDEN, 6)
        self.fir = nn.Linear(HIDDEN, 2 * TAPS)
        self.analog = ConvStack(8, 4, (1, 8, 32))
        self.priors = nn.ModuleList(ConvStack(10, 2, (1, 4, 16, 48)) for _ in range(2))
        self.tail_model = TailForecast()
        if arm in DIRECTION_ARMS:
            self.direction = ConvStack(12, 2, (1, 4, 12), spectral=True)
        self.mix = nn.Sequential(nn.Linear(HIDDEN + 6, HIDDEN), nn.SiLU(),
                                 nn.Linear(HIDDEN, 3 if arm == "counterfactual_route" else 1))

    def refine_measurement(self, observed, noise, rotation):
        return noise

    def capture_coordinate(self, probability):
        return probability

    def forward(self, received, *, details=False):
        if received.ndim != 2 or not received.is_complex() or received.shape[-1] not in (256, 8192):
            raise ValueError("Expected native complex packets of length 256 or 8192")
        n = received.shape[-1]
        scale = power(received).clamp_min(1e-12).sqrt()
        y = received / scale
        lag1 = F.pad(y[:, 1:] * y[:, :-1].conj(), (1, 0))
        lag8 = F.pad(y[:, 8:] * y[:, :-8].conj(), (8, 0))
        features = torch.cat((iq(y), iq(lag1), iq(lag8), iq(y.square())), 1)
        raw = self.temporal(features)
        temporal_noise = .9 * as_complex(raw[:, :2].tanh())
        temporal_prior = .35 * as_complex(raw[:, 2:].tanh())
        rotation = carrier_frame(y)
        fy, fn = spectrum(y, rotation), spectrum(temporal_noise, rotation)
        p = fy.abs().square()
        floor = (p.median(-1, keepdim=True).values / .69314718).clamp_min(1e-5)
        norm = p / floor
        rank = (p - 1.8 * floor).clamp_min(0.) / (p + floor)
        within = F.adaptive_avg_pool1d(norm.log1p(), 16)
        signature = F.normalize(within - within.mean(-1, keepdim=True), dim=-1)
        peers = (5 * (signature @ signature.transpose(-1, -2))).softmax(-1)
        high = peers @ norm
        local_diff = (fy - fn).abs().square() / floor
        joint = fy.conj() * fn / (p + floor).clamp_min(1e-6)
        tf = torch.stack((norm.log1p(), high.log1p(), local_diff.log1p(),
                          (fn.abs().square() / floor).log1p(), rank, peers @ rank,
                          joint.real.clamp(-3., 3.), joint.imag.clamp(-3., 3.),
                          fy.real / (p + floor).sqrt(), fy.imag / (p + floor).sqrt()), 2)
        spec = self.spectral(tf.flatten(0, 1)).unflatten(0, tf.shape[:2])
        real_gain, phase_freedom, metric, coarse_f = spec.unbind(2)
        axis = fy / (p + .015 * floor).clamp_min(1e-10).sqrt()
        radial = (fn * axis.conj()).real * axis
        other = fn - radial
        if self.arm == "masked_inverse":
            freedom = .1 + .8 * phase_freedom.sigmoid()
        else:
            # Protect weak spectral structure and dominant coherent phase on the observed lattice.
            # A learned phase correction remains possible under independently measured noise evidence.
            freedom = (.08 + .5 * phase_freedom.sigmoid()) * (1 - .85 * rank)
        draft = 1.3 * real_gain.sigmoid() * (radial + freedom * other)
        original_noise = unframe(draft, rotation)
        if self.arm in DIRECTION_ARMS:
            original_power = power(draft)
            energy = original_power.clamp_min(1e-10)
            orientation = draft / energy.sqrt()
            direction_features = torch.cat((tf, iq(orientation).clamp(-4., 4.)), 2)
            edit = self.direction(direction_features.flatten(0, 1)).unflatten(0, tf.shape[:2])
            step = .6 * torch.complex(edit[:, :, 0].tanh(), edit[:, :, 1].tanh()) * energy.sqrt()
            step = step - real_dot(step, draft) / energy * draft
            proposal = draft + step
            fixed_dose = proposal * (energy / power(proposal).clamp_min(1e-10)).sqrt()
            rotated = torch.where(original_power > 1e-10, fixed_dose, draft)
            noise = unframe(rotated, rotation)
        else:
            noise = original_noise
        noise = self.refine_measurement(y, noise, rotation)
        compressed = power(noise).clamp_min(1e-12).sqrt()
        prefix = y[:, :24].flip(-1)
        after = y[:, 25:49]
        edge = real_dot(prefix, after) / (power(prefix) * power(after)).clamp_min(1e-8).sqrt()
        stats = self.summary(torch.cat((features.mean(-1), features.square().mean(-1).add(1e-8).sqrt(),
                                        edge, compressed), -1))
        delay_logit, damage, raw_lambda, station_phase, stage1, stage2 = self.geometry(stats).split(1, -1)
        damage = damage.sigmoid()
        delay_prob = self.capture_coordinate(delay_logit.sigmoid()) * (self.delay / 24.)
        meas_mask, support = frame_masks(y, delay_prob)
        meas_mask = meas_mask * (.72 + .28 * delay_logit.sigmoid())
        measurement = y - damage * noise
        before_direction = y - damage * original_noise
        carrier = (1 - delay_prob) * measurement + delay_prob * shift(measurement, self.delay)
        # The starting IQ uses zero for missing support instead of making reflected tail look observed.
        known = support * carrier
        spec_prior = unframe(coarse_f.tanh() * .14 * axis * p.add(.02).sqrt(), rotation)
        coarse = known + support * damage * (temporal_prior + spec_prior)
        # Keep the tail head norm scale tied to the actual preceding source support.
        end = torch.full((len(y),), n - TAIL, device=y.device, dtype=torch.long)
        tail, spread = self.tail_model(coarse, end)
        tail_field = F.pad(tail * torch.sigmoid(-spread), (n - TAIL, 0))
        coarse = coarse + (1 - support) * tail_field

        a, b, c, d = self.analog(torch.cat((iq(y), iq(measurement), iq(carrier), iq(lag1)), 1)).unbind(1)
        h1, h2 = (.18 * self.fir(stats).tanh()).chunk(2, -1)
        delta = F.one_hot(torch.zeros(len(y), dtype=torch.long, device=y.device), TAPS).to(y.real.dtype)
        tap = torch.complex(h1 + (1 - delay_prob) * delta + delay_prob * delta.roll(TAIL, -1), h2)
        tap = tap / tap.norm(dim=-1, keepdim=True).clamp_min(.55)
        theta = torch.pi * station_phase.tanh() + .55 * b.tanh()
        main = torch.polar((.75 * a.tanh()).exp(), theta)
        action = ReceiveAction(tap, main, .18 * torch.complex(c.tanh(), d.tanh()))
        variance = .05 + .8 * raw_lambda.sigmoid()
        precision = .25 + 1.5 * metric.sigmoid()
        current = coarse
        stages = []
        for module, amount in zip(self.priors, (stage1, stage2), strict=True):
            residual = measurement - action.apply(current)
            pulled = action.adjoint(meas_mask * residual)
            prior = coarse + support * damage * .3 * as_complex(
                module(torch.cat((iq(y), iq(measurement), iq(coarse), iq(current), iq(pulled)), 1)).tanh())
            solved = solve(action, measurement, current, prior, variance, meas_mask, support, precision, rotation)
            current = current + damage * amount.sigmoid() * (solved - current)
            stages.append(current)

        delta_native = action.apply(current) - measurement
        phase = measurement / measurement.abs().clamp_min(.075)
        radial = (delta_native * phase.conj()).real * phase
        credible = .75 * radial + .25 * delta_native
        # A canonical estimate has an explicit valid support. Uncertain tail is treated separately.
        native_route = measurement + damage * credible
        canonical_route = (1 - delay_prob) * native_route + delay_prob * current
        conservative = (1 - delay_prob) * measurement + delay_prob * (known + (1 - support) * tail_field)
        base = (1 - delay_prob) * y + delay_prob * known
        delta_p = canonical_route - base
        delta_a = conservative - base
        gating = self.mix(torch.cat((stats, power(delta_p), power(delta_a),
                                     real_dot(delta_p, delta_a), damage, delay_prob, spread), -1))
        if self.arm == "counterfactual_route":
            probability = gating.softmax(-1)
            final = probability[:, :1] * base + probability[:, 1:2] * conservative + probability[:, 2:] * canonical_route
        else:
            strength = gating.sigmoid()
            final = conservative + strength * (canonical_route - conservative)
        if details:
            return Readouts(final, measurement, before_direction, carrier, coarse, tuple(stages), action, scale, delay_logit, damage,
                            support, tail, spread, gating, (base, conservative, canonical_route))
        return final * scale


def detail_error(estimate, target, rotation):
    a, b = spectrum(estimate, rotation), spectrum(target, rotation)
    p = b.abs().square()
    med = p.median(-1, keepdim=True).values
    shoulder = (p / (p + med + .004)) / (1 + p / (.06 + med))
    phase_match = (a * b.conj()).real / (a.abs() * b.abs() + .003)
    return ((.7 * (a - b).abs().square() + .3 * p * (1 - phase_match)) * shoulder).mean((-1, -2))[:, None]


def train_loss(model, observed, clean, reference, signal, active, probe, forward, adjoint, ends):
    st = model(observed, details=True)
    y = observed / st.scale
    z = signal / st.scale
    x = clean / st.scale
    gauge = reference / st.scale
    active = active[:, None].to(y.real.dtype)
    delay = model.delay / 24.
    target = z + active * delay * (x - z)
    relative = .06 + power(y - z)
    meas_error = power(st.measurement - z)
    # Compare actual actuator changes to the angular and amplitude observations on the same packet.
    correction = y - st.measurement
    wanted = y - z
    helpful = real_dot(correction, wanted)
    harm = F.relu(power(correction) - 2 * helpful)
    sideways = F.relu(power(correction) - helpful.square() / power(wanted).clamp_min(.002))
    loss = power(st.final - target) + .11 * shape(st.final, target)
    loss = loss + (.6 * meas_error + .25 * harm + .1 * sideways) / relative
    loss = loss + .3 * power(st.action.apply(gauge) - z)
    lp = power(st.action.apply(probe) - forward) / power(forward).clamp_min(.06)
    la = power(st.action.adjoint(probe) - adjoint) / power(adjoint).clamp_min(.06)
    eye = .2 * power(st.action.apply(probe) - probe)
    loss = loss + active * (.24 * lp + .24 * la) + (1 - active) * eye
    for v in (st.coarse, *st.states):
        loss = loss + .12 * power(st.window * (v - gauge))
    aux, logvar = model.tail_model(gauge, ends)
    ix = ends[:, None] + torch.arange(TAIL, device=y.device)[None]
    truly = gauge.gather(-1, ix)
    # Learn uncertainty but prevent it from removing the direct tail reconstruction signal.
    tail_cost = power(aux - truly)
    loss = loss + .16 * (tail_cost + (-logvar).exp() * tail_cost + .35 * logvar)
    loss = loss + .2 * active * delay * power(st.tail - gauge[:, -TAIL:])
    loss = loss + (.4 * F.binary_cross_entropy_with_logits(st.delayed, active, reduction="none")
                   + .15 * (st.activity - power(wanted) / (.08 + power(wanted))).square())
    if model.arm != "masked_inverse":
        rotation = carrier_frame(y)
        loss = loss + .45 * detail_error(st.measurement, z, rotation) + .45 * detail_error(st.final, target, rotation)
    if model.arm in DIRECTION_ARMS:
        estimate = spectrum(correction, rotation)
        exact = spectrum(wanted, rotation)
        # Match direction independent of dose, even when raw low-energy bins dominate counting.
        width = estimate.shape[-1]
        bands = 16
        a = estimate.unflatten(-1, (bands, width // bands))
        b = exact.unflatten(-1, (bands, width // bands))
        da = a / power(a).clamp_min(1e-10).sqrt()
        db = b / power(b).clamp_min(1e-10).sqrt()
        reliability = power(b) / (.015 + power(b))
        relative_direction = power(da - db)
        if model.arm == "equal_dose_fingerprint":
            signal_bins = spectrum(z, rotation).unflatten(-1, (bands, width // bands))
            band_signal = power(signal_bins)
            ratio = band_signal / (.008 + power(b))
            weak = torch.exp(-.5 * ratio.clamp_min(.06).log().square())
            reliability = reliability * (1 + 1.6 * weak)
        angle = (reliability * relative_direction).mean((1, 2)).clamp_max(4.)
        loss = loss + .65 * active * angle
    if model.arm == "counterfactual_route":
        errors = torch.cat([power(v.detach() - target) + .16 * shape(v.detach(), target)
                            for v in st.candidates], -1)
        probability = (-errors / (.05 + .15 * relative)).softmax(-1)
        loss = loss - .35 * (st.costs.log_softmax(-1) * probability).sum(-1, keepdim=True)
    return (loss + 1.5 * (1 - active) * power(st.final - y)).mean()
