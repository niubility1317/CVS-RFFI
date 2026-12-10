"""Source-pair consistency and local writeback for native complex IQ restoration."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .factorized_iq_restore import (
    ConvStack, carrier_frame, iq, power, real_dot, shape, spectrum,
)
from .supported_iq_model import CONTEXT, TAIL, SupportedRestorer, detail_error


ARMS = ("conservative_inverse", "paired_noise", "probe_preserving")


class Result(NamedTuple):
    final: torch.Tensor
    measured: torch.Tensor
    anchor: torch.Tensor
    candidate: torch.Tensor
    gate: torch.Tensor
    raw: object
    coordinates: torch.Tensor
    tail_edit: torch.Tensor


def no_wrap_advance(z, delay):
    if delay == 0:
        return z
    return F.pad(z[:, delay:], (0, delay))


def fractional_advance(z, delay):
    """Advance only over captured samples; return the interpolation support."""
    n = z.shape[-1]
    target = torch.arange(n, device=z.device, dtype=z.real.dtype)[None] + delay
    left = target.floor().to(torch.long)
    a = target - left
    inside0 = left < n
    inside1 = left + 1 < n
    w0, w1 = (1 - a) * inside0, a * inside1
    x = w0 * z.gather(1, left.clamp(0, n - 1)) + w1 * z.gather(1, (left + 1).clamp(0, n - 1))
    return x, w0 + w1


def soft_clip(edit, max_rms):
    rms = power(edit).clamp_min(1e-12).sqrt()
    return edit * (max_rms / rms).clamp_max(1.)


def coherence(a, b):
    return real_dot(a, b) / (power(a) * power(b)).clamp_min(1e-12).sqrt()


class ConsistentRestorer(nn.Module):
    def __init__(self, arm, delay, measurement=None, *, transport=False):
        super().__init__()
        if arm not in ARMS or delay not in (0, 24):
            raise ValueError("Unknown source-pair architecture")
        self.arm = arm
        self.delay = delay
        self.transport = transport
        self.restorer = (SupportedRestorer("counterfactual_route", delay)
                         if measurement is None else measurement)
        self.gate = ConvStack(13, 2, (1, 4, 16, 48))
        self.coherence = nn.Sequential(nn.Linear(12, 40), nn.SiLU(), nn.Linear(40, 1))

    def forward(self, y, *, details=False):
        r = self.restorer(y, details=True)
        observed = y / r.scale
        z = r.measurement
        x = r.states[-1]
        receiver = r.action.apply(x)
        n = observed - z
        noise_size = power(n).clamp_min(1e-8).sqrt()
        phase = z / z.abs().clamp_min(.08)
        inphase = ((receiver - z) * phase.conj()).real * phase
        diff = receiver - z
        # Keep the measured phase as an explicit native-coordinate candidate.
        delay_prob = r.delayed.sigmoid()
        coordinate = delay_prob * (self.delay / 24.)
        anchor = no_wrap_advance(z, self.delay)
        if self.delay:
            anchor = anchor + F.pad(r.tail * (-r.log_spread).sigmoid(), (y.shape[-1] - TAIL, 0))
        d = x - anchor
        latent_delta = soft_clip(d, .32 + .65 * noise_size)
        residual = observed - receiver
        gate_inputs = torch.cat((iq(observed), iq(z), iq(receiver), iq(residual), iq(n),
                                 r.activity[..., None].expand(-1, 1, y.shape[-1]),
                                 r.window[:, None], iq(r.final)[:, :1]), dim=1)
        g = self.gate(gate_inputs).sigmoid()
        evidence = torch.cat((power(n), power(diff), power(residual), power(d), power(receiver - observed),
                              power(x - r.coarse), coherence(n, diff), coherence(n, residual),
                              coherence(z, receiver), r.activity, delay_prob, r.log_spread), -1)
        support_trust = self.coherence(evidence).sigmoid()
        native_delta = soft_clip(.85 * inphase + .15 * g[:, 1] * diff, .35 * noise_size + .012)
        native_improved = z + support_trust * g[:, 0] * native_delta
        source_improved = anchor + support_trust * g[:, 1] * latent_delta
        if self.transport:
            # Transport the measured anchor and its candidate edit to the same output lattice.
            # An unobserved tail receives a separate uncertain forecast.
            shift = coordinate * self.delay
            aligned, visible = fractional_advance(z, shift)
            native_edit, _ = fractional_advance(g[:, 0] * native_delta, shift)
            normalized = (1. + coherence(z, receiver)) * .5
            consistency = (.25 + .75 * normalized.clamp(0., 1.)) * support_trust
            solve_edit = soft_clip(visible * (x - aligned), .18 + .65 * noise_size)
            tail = F.pad(r.tail * (-r.log_spread).sigmoid(), (y.shape[-1] - TAIL, 0))
            tail_edit = (1. - visible) * tail
            anchor = aligned + tail_edit
            output = anchor + consistency * (
                (1. - coordinate) * native_edit + coordinate * g[:, 1] * solve_edit)
            result = Result(output, z, anchor, x, g, r, coordinate, tail_edit)
            return result if details else output * r.scale
        if self.arm == "conservative_inverse":
            alpha = coordinate * support_trust
            output = (1. - alpha) * native_improved + alpha * source_improved
        else:
            # A soft blend of a delayed view and an aligned view creates a second ghost path.
            # Choose one lattice per packet and train a straight-through synchronization gate.
            hard = (coordinate > .5).to(coordinate.dtype)
            choose = coordinate + (hard - coordinate).detach()
            if self.arm == "probe_preserving":
                # In the source lattice leave the measured-prefix anchor as a recoverable candidate.
                support = (1. - r.window) + r.window * support_trust
                source_improved = anchor + support * g[:, 1] * latent_delta
            output = (1. - choose) * native_improved + choose * source_improved
            alpha = choose
        tail_edit = F.pad(alpha * source_improved[:, -TAIL:], (y.shape[-1] - TAIL, 0))
        result = Result(output, z, (1. - alpha) * z + alpha * anchor,
                        (1. - alpha) * receiver + alpha * x, g, r, alpha, tail_edit)
        if details:
            return result
        return output * r.scale


def one_loss(model, result, observed, clean, reference, signal, active, probe_data, ends, *,
             delay_target=None, learned_geometry=False):
    raw = result.raw
    y = observed / raw.scale
    s = signal / raw.scale
    x = clean / raw.scale
    ref = reference / raw.scale
    b = active[:, None].to(x.real.dtype)
    timing = b if delay_target is None else delay_target[:, None].to(x.real.dtype)
    geometry = timing if learned_geometry else b * (model.delay / 24.)
    target = s + geometry * (x - s)
    d = y - result.measured
    n = y - s
    den = .06 + power(n)
    stat = F.binary_cross_entropy_with_logits(raw.delayed, timing, reduction="none")
    detect = (raw.activity - power(n) / (.08 + power(n))).square()
    obs = (power(result.measured - s) + .2 * F.relu(power(d) - 2 * real_dot(d, n))) / den
    fidelity = power(result.final - target) + .15 * shape(result.final, target)
    fidelity = fidelity + 1.7 * (1. - b) * power(result.final - y)
    support = .10 * power(raw.window * (raw.coarse - ref))
    for value in raw.states:
        support = support + .095 * power(raw.window * (value - ref))
    # The archive probe is in the aligned source gauge, in units of the original receiver map.
    p, ap, ah = probe_data
    action = power(raw.action.apply(ref) - s)
    id_loss = b * ((power(raw.action.apply(p) - ap) / power(ap).clamp_min(.06))
                   + (power(raw.action.adjoint(p) - ah) / power(ah).clamp_min(.06)))
    aux, logvar = model.restorer.tail_model(ref, ends)
    ix = ends[:, None] + torch.arange(TAIL, device=y.device)[None]
    tail_error = power(aux - ref.gather(-1, ix))
    tail = .14 * (tail_error * (1 + (-logvar).exp()) + .35 * logvar)
    tail = tail + .22 * geometry * power(raw.tail - ref[:, -TAIL:])
    # The internal candidate remains live during joint optimization.
    internal = .15 * power(raw.final - target)
    loss = fidelity + .75 * obs + support + .3 * stat + .15 * detect
    loss = loss + .32 * action + .22 * id_loss + tail + internal
    return loss.mean()


def training_loss(model, first, second, clean, reference, signal, active, probe, forward, adjoint, ends):
    # Both draws come from the same physical packet and exactly the same receive action.
    first_out = model(first, details=True)
    pr = (probe, forward, adjoint)
    loss = one_loss(model, first_out, first, clean, reference, signal, active, pr, ends)
    if model.arm == "conservative_inverse":
        return loss

    twin = model(second, details=True)
    loss = .55 * loss + .45 * one_loss(model, twin, second, clean, reference, signal, active, pr, ends)
    s_level = power(signal).clamp_min(.01)
    hard_gate = active[:, None].to(signal.real.dtype)
    # Supervise cancellation of the known noise redraw while preserving the common waveform.
    first_s = first_out.measured * first_out.raw.scale
    twin_s = twin.measured * twin.raw.scale
    first_x = first_out.final * first_out.raw.scale
    twin_x = twin.final * twin.raw.scale
    twin_error = (power(first_s - twin_s) + .35 * power(first_x - twin_x)) / s_level
    rotation = carrier_frame(first / first_out.raw.scale)
    redraw = spectrum((first_s - twin_s) / s_level.sqrt(), rotation)
    anchor_shape = spectrum(signal / s_level.sqrt(), rotation).abs().square()
    whitened = (redraw.abs().square() / (.10 + anchor_shape)).mean((1, 2))[:, None]
    # The detail anchor supervises original-relative signal statistics, not a class label.
    detail = detail_error(first_s / s_level.sqrt(), signal / s_level.sqrt(), rotation)
    loss = loss + (.60 * hard_gate * twin_error + .25 * detail + .1 * whitened).mean()
    if model.arm != "probe_preserving":
        return loss

    # A fixed linear receive action permits an exact symmetric small perturbation.
    # The source clean and phase-aligned reference differ by a unit gauge.
    gauge = (reference * clean.conj()).mean(-1, keepdim=True)
    gauge = gauge / gauge.abs().clamp_min(1e-8)
    probe_level = power(forward).clamp_min(.01).sqrt()
    eps = .07 * (s_level.sqrt() / probe_level).clamp(.25, 3.)
    yz0, yz1 = first + eps * forward, first - eps * forward
    p0 = model(yz0, details=True)
    p1 = model(yz1, details=True)
    tangent_z = (p0.measured * p0.raw.scale - p1.measured * p1.raw.scale) / (2. * eps)
    tangent_y = (p0.final * p0.raw.scale - p1.final * p1.raw.scale) / (2. * eps)
    output_probe = forward + (model.delay / 24.) * (probe * gauge.conj() - forward)
    # A target has meaningful support only when its causal samples reach the receiver.
    support = first_out.raw.window.detach()
    tangent = power(tangent_z - forward) / power(forward).clamp_min(.02)
    tangent = tangent + .40 * power(support * (tangent_y - output_probe)) / power(output_probe).clamp_min(.02)
    return loss + .32 * (hard_gate * tangent).mean()
