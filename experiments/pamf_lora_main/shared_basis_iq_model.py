"""Equal-dose spectral directions with a single supported recovery writeback."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .carrier_band_iq_model import recenter, top_band
from .factorized_iq_restore import ConvStack, carrier_frame, iq, power, real_dot, spectrum, unframe
from .hard_aperture_iq_model import HardCapture, supported_step
from .source_pair_consistency_model import no_wrap_advance, one_loss, soft_clip
from .supported_iq_model import TAIL, frame_masks


ARMS = ("basis_cartesian", "basis_ranked", "basis_shape")
SUPPORT_ARMS = ("support_signal", "support_remaining")
BRANCHES = ("gain", "orthogonal", "cartesian")


class BasisResult(NamedTuple):
    final: torch.Tensor
    measured: torch.Tensor
    raw: object
    anchor: torch.Tensor
    candidates: torch.Tensor
    logits: torch.Tensor | None
    original: torch.Tensor
    support_logits: torch.Tensor | None
    support: torch.Tensor


def equal_power(candidate, reference):
    current = power(candidate)
    desired = power(reference)
    factor = (desired.clamp_min(1e-10) / current.clamp_min(1e-10)).sqrt()
    active = (current > 1e-10) & (desired > 1e-10)
    return torch.where(active, factor * candidate, reference)


class BasisRestorer(nn.Module):
    def __init__(self, arm, delay, *, shared_geometry=False):
        super().__init__()
        if arm not in ARMS + SUPPORT_ARMS or delay not in (0, 24):
            raise ValueError("Unknown basis architecture or aperture")
        self.arm = arm
        self.delay = delay
        self.shared_geometry = shared_geometry
        self.restorer = HardCapture("masked_inverse", delay)
        self.fixed_cartesian = arm == "basis_cartesian" or arm in SUPPORT_ARMS
        self.band = ConvStack(9, 2 if self.fixed_cartesian else 5, (1, 3, 12), spectral=True)
        if arm in SUPPORT_ARMS:
            self.support_rank = ConvStack(9, 1, (1, 3, 12), spectral=True)
        self.gate = ConvStack(10, 1, (1, 4, 16, 48))

    def measurement(self, observed, estimate, *, fixed_support=False):
        frame = carrier_frame(observed)
        freq = spectrum(observed, frame)
        old = spectrum(estimate, frame)
        center = freq.abs().argmax(-1, keepdim=True)
        peak = freq.gather(-1, center)
        phase = torch.polar(torch.ones_like(peak.real), peak.angle())
        level = peak.abs().clamp_min(.1)
        noise_level = power(old).clamp_min(1e-8).sqrt()
        aligned = recenter(freq, center) * phase.conj() / level
        base = recenter(old, center) * phase.conj() / noise_level
        residual = recenter(freq - old, center) * phase.conj() / level
        mag = aligned.abs().square()
        observed_support = top_band(aligned)
        concentration = mag.topk(16, dim=-1).values.sum(-1, keepdim=True) / mag.sum(-1, keepdim=True).clamp_min(1e-8)
        features = torch.stack((aligned.real, aligned.imag, base.real, base.imag, residual.real, residual.imag,
                                mag.log1p(), observed_support.to(mag.dtype), concentration.expand_as(mag)), 2)
        flattened = features.flatten(0, 1)
        out = self.band(flattened).unflatten(0, aligned.shape[:2])
        support = observed_support
        support_logits = None
        hard = observed_support
        if self.arm in SUPPORT_ARMS:
            support_logits = self.support_rank(flattened).unflatten(0, aligned.shape[:2])[:, :, 0]
            if self.arm == "support_remaining":
                support_logits = support_logits + .16 * (residual.abs().square().log1p()
                                                        + (aligned - residual).abs().square().log1p())
            if not fixed_support:
                top = support_logits.topk(aligned.shape[-1] // 4, dim=-1)
                hard = torch.zeros_like(observed_support).scatter(-1, top.indices, True)
                soft = ((support_logits - top.values[..., -1:].detach()) / .30).sigmoid()
                support = hard.to(mag.dtype) + (soft - soft.detach())
        proposal = support * (base + .7 * torch.complex(out[:, :, 0].tanh(), out[:, :, 1].tanh()))
        unit = torch.polar(torch.ones_like(aligned.real), aligned.angle())
        radial = (proposal * unit.conj()).real * unit
        basis = torch.stack((radial, proposal - radial, proposal), 2)
        original = support * base
        choices = equal_power(basis, original[:, :, None]) + (base - original)[:, :, None]

        def undo(z):
            return recenter(z * noise_level * phase, -center)

        restored = torch.stack([undo(v) for v in choices.unbind(2)], 2)
        logits = None
        if self.fixed_cartesian:
            chosen = restored[:, :, 2]
        else:
            weight = support * (mag / (mag + .04))
            logits = (out[:, :, 2:] * weight[:, :, None]).sum(-1) / weight.sum(-1, keepdim=True).clamp_min(1e-8)
            soft = (logits / .35).softmax(-1)
            hard = F.one_hot(logits.argmax(-1), len(BRANCHES)).to(soft.dtype)
            selected = hard + (soft - soft.detach())
            chosen = (restored * selected[..., None]).sum(2)
        mask_logits = None if support_logits is None else recenter(support_logits, -center)
        return observed - unframe(chosen, frame), restored, logits, old, mask_logits, recenter(hard, -center)

    def forward(self, received, *, details=False):
        raw = self.restorer(received, details=True)
        observed = received / raw.scale
        measured, candidates, logits, original, mask_logits, support_band = self.measurement(
            observed, observed - raw.measurement)
        coord = self.restorer.capture_coordinate(raw.delayed.sigmoid()) * (self.delay / 24.)
        capture, support = frame_masks(measured, coord)
        tail = F.pad(raw.tail * (-raw.log_spread).sigmoid(), (measured.shape[-1] - TAIL, 0))
        anchor = (1 - coord) * measured + coord * no_wrap_advance(measured, self.delay) + (1 - support) * tail

        stage = raw.states[0]
        receiver = raw.action.apply(stage)
        error = measured - raw.action.apply(anchor)
        adjoint = raw.action.adjoint(capture * error)
        size = power(observed - measured).clamp_min(1e-10).sqrt()
        features = torch.cat((iq(observed), iq(measured), iq(receiver), iq(error), iq(adjoint)), 1)
        gate = self.gate(features).sigmoid()[:, 0]
        source = gate * soft_clip(stage - anchor, .16 + .55 * size)
        delta = receiver - measured
        unit = torch.polar(torch.ones_like(measured.real), measured.angle())
        radial = (delta * unit.conj()).real * unit
        native = gate * soft_clip(.85 * radial + .15 * delta, .20 * size + .006)
        if self.arm == "basis_shape":
            source = .65 * source + .35 * gate * soft_clip(adjoint, .16 + .55 * size)
            canonical = supported_step(raw.action, anchor, source, measured, capture, support)
            agreement = (1. + (real_dot(delta, observed - measured)
                               / (power(delta) * power(observed - measured)).clamp_min(1e-9).sqrt())).clamp(0., 2.)
            native = (1. - .35 * agreement) * native
        else:
            canonical = anchor + support * source
        final = (1 - coord) * (measured + native) + coord * canonical

        if not details:
            return final * raw.scale
        return BasisResult(final, measured, raw, anchor, candidates, logits, original, mask_logits, support_band)


def same_dose_readouts(received, state):
    q = received / state.raw.scale
    rotation = carrier_frame(q)
    reference = power(state.original)
    torch.testing.assert_close(power(state.candidates), reference[:, :, None].expand_as(power(state.candidates)),
                               atol=2e-6, rtol=2e-4)
    return [(q - unframe(v, rotation)) * state.raw.scale for v in state.candidates.unbind(2)]


def lag_error(value, target, support):
    total = 0
    for lag in (1, 4, 16):
        valid = support[:, lag:] * support[:, :-lag]
        diff = value[:, lag:] * value[:, :-lag].conj() - target[:, lag:] * target[:, :-lag].conj()
        total = total + (valid * diff.abs()).mean(-1, keepdim=True)
    return total / (.08 + power(target))


def basis_loss(model, state, observed, clean, reference, signal, active, probe_data, ends, *, delay_target=None):
    loss = one_loss(model, state, observed, clean, reference, signal, active, probe_data, ends,
                    delay_target=delay_target, learned_geometry=model.shared_geometry)
    q = observed / state.raw.scale
    z = signal / state.raw.scale
    frame = carrier_frame(q)
    exact = spectrum(q - z, frame)[:, :, None]
    signal_band = top_band(spectrum(z, frame))[:, :, None]
    gain = (2 * real_dot(signal_band * state.candidates, exact)
            - power(signal_band * state.candidates)) / (.035 + power(signal_band * exact))
    selected = spectrum(q - state.measured, frame)[:, :, None]
    cost = power(signal_band * (selected - exact)) / (.035 + power(signal_band * exact))
    strength = active[:, None, None, None].to(q.real.dtype)
    loss = loss + .58 * (strength * cost).mean() - .10 * (strength * gain).mean()
    if state.logits is not None:
        labels = gain.detach().squeeze(-1)
        centered = labels - labels.mean(-1, keepdim=True)
        pred = state.logits - state.logits.mean(-1, keepdim=True)
        error = F.smooth_l1_loss(pred, centered, beta=.08, reduction="none")
        loss = loss + .5 * (error * strength.squeeze(-1)).mean()
    if state.support_logits is not None:
        target_band = signal_band.squeeze(2)
        if model.arm == "support_remaining":
            received_signal = spectrum(z, frame)
            density = received_signal.abs().square()
            relevance = density / (density + .01 + density.median(-1, keepdim=True).values)
            remaining = (exact.squeeze(2) - state.original).abs() * relevance.clamp_min(1e-8).sqrt()
            target_band = torch.where(active[:, None, None], top_band(remaining), target_band)
        expected = target_band.to(state.support_logits.dtype)
        reweight = 1. + 2. * expected
        objective = F.binary_cross_entropy_with_logits(state.support_logits, expected, reduction="none")
        loss = loss + .35 * (objective * reweight).mean()
    if model.arm == "basis_shape":
        target = (clean if model.delay else signal) / state.raw.scale
        support = state.raw.window
        move = support * (state.final - state.anchor)
        residual = support * (target - state.anchor)
        regret = F.relu(power(move) - 2 * real_dot(move, residual)) / (.06 + power(residual))
        preservation = F.relu(lag_error(state.final, target, support)
                              - lag_error(state.anchor, target, support).detach())
        loss = loss + (.40 * regret + .32 * preservation).mean()
    return loss


def training_loss(model, received, _second, clean, reference, signal, active, p, ap, ah, ends, *, delay_target=None):
    state = model(received, details=True)
    return basis_loss(model, state, received, clean, reference, signal, active, (p, ap, ah), ends,
                      delay_target=delay_target)
