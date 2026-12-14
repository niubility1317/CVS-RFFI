"""Isolate the observation operator from the fusion CNN; adapt from one IQ frame."""
import numpy as np
import torch
from torch import nn

import bindings as b
from aperture import (Aperture, ContextCorrection, SEED, STEPS, WIDTH, fit_operator,
                      solve_operator, source_frames)
from iq_inverse import delay, power

RUN = "20261215-phase1-iq-conditional-wisig-lora-m8-r09"
ARMS = ("B1", "B2", "B3", "B4")
LOG_RATIOS = (-3, -2, -1, 0, 1)
BINS = 32


class IdentityContext(ContextCorrection):
    """Identical local processing, but no source-fitted frame mapping."""
    def __init__(self):
        super().__init__()
        self.operator = None

    def estimate(self, aligned):
        return aligned


class UniformCorrection(nn.Module):
    """A single trained weight on the A3 innovation, shared by all samples and packets."""
    def __init__(self):
        super().__init__()
        self.register_buffer("operator", torch.zeros(WIDTH, WIDTH, dtype=torch.complex64))
        self.strength = nn.Parameter(torch.zeros(()))

    def forward(self, y, z, timing):
        p = timing.softmax(1)[:, 1:] if timing is not None else y.real.new_zeros(len(y), 1)
        aligned = y + p*(delay(y, -24) - y)
        prior = (aligned.reshape(-1, WIDTH) @ self.operator).reshape_as(y)
        return z + self.strength.tanh() * (prior - z)


def calibration(observed, signal, operator):
    # One immutable response curve per source bank. No NumPy bridge is required.
    def energy(x):
        return np.maximum(np.mean(np.abs(x)**2, axis=1), 1e-12)
    pred = observed @ np.asarray(operator.tolist())
    proxy = np.log10(energy(observed - pred) / energy(pred)).clip(-6., 4.)
    truth = np.log10(energy(observed - signal) / energy(signal)).clip(-3., 1.)
    chunks = np.array_split(proxy.argsort(), BINS)
    knots = np.array([(np.median(proxy[i]), np.median(truth[i])) for i in chunks])
    if not np.isfinite(knots).all() or np.any(np.diff(knots[:, 0]) <= 0):
        raise ValueError("Source noise ratio is not identifiable")
    return torch.tensor(knots.tolist(), dtype=torch.float32)


class ConditionalContext(ContextCorrection):
    def __init__(self):
        super().__init__()
        self.register_buffer("knots", torch.zeros(BINS, 2))
        self.register_buffer("operators", torch.zeros(len(LOG_RATIOS), WIDTH, WIDTH,
                                                      dtype=torch.complex64))

    def log_ratio(self, frames):
        pred = frames @ self.operator
        residual = power(frames - pred).mean(1).clamp_min(1e-12)
        level = power(pred).mean(1).clamp_min(1e-12)
        x = (residual / level).log10()
        coords, values = self.knots.unbind(1)
        pos = torch.searchsorted(coords.contiguous(), x.contiguous()).clamp(1, BINS - 1)
        left = pos - 1
        mix = ((x - coords[left]) / (coords[pos] - coords[left]).clamp_min(1e-8)).clamp(0., 1.)
        return values[left] + mix * (values[pos] - values[left])

    def estimate(self, aligned):
        frames = aligned.reshape(-1, WIDTH)
        ratio = self.log_ratio(frames)
        out = torch.zeros_like(frames)
        for i, level in enumerate(LOG_RATIOS):
            weight = (1. - (ratio - level).abs()).clamp_min(0.)
            out = out + weight[:, None] * (frames @ self.operators[i])
        return out.reshape_as(aligned)


class Conditional(Aperture):
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__("A1")
        self.arm = arm
        self.context = dict(B1=IdentityContext, B2=UniformCorrection,
                            B3=ContextCorrection, B4=ConditionalContext)[arm]()

    def prepare_source(self, src, side, bank):
        if side not in b.SIDES or src != b.PARENT / side:
            raise ValueError("Operator and parent source differ")
        if self.arm == "B1":
            return
        if self.arm == "B2":
            self.context.operator.copy_(fit_operator(bank, side))
            return
        obs, sig, target = source_frames(bank, side)
        noise = obs - sig
        signal_gram = sig.conj().T @ sig
        noise_gram = noise.conj().T @ noise
        cross = sig.conj().T @ target
        ctx = self.context
        ctx.operator.copy_(solve_operator(signal_gram + noise_gram, cross))
        if self.arm == "B4":
            ratio = noise_gram.trace().real / signal_gram.trace().real
            if not np.isfinite(ratio) or ratio <= 0:
                raise ValueError("Invalid training noise energy")
            ctx.knots.copy_(calibration(obs, sig, ctx.operator))
            for i, level in enumerate(LOG_RATIOS):
                gram = signal_gram + (10.**level / ratio) * noise_gram
                ctx.operators[i].copy_(solve_operator(gram, cross))
