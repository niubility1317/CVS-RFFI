"""Learn a shared 256-sample observation prior from this side's source pairs only."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import bindings as b
from iq_inverse import power, iq, delay, gradient, Residual
from measurement import NativeMeasurement
from repeat_fusion import RepeatCorrection

RUN = "20261215-phase1-iq-aperture-wisig-lora-m8-r08"
ARMS = ("A1", "A2", "A3", "A4")
SEED = 2026121551
STEPS = 4000
FRAMES = 8192
WIDTH = 256


def source_frames(bank, side):
    if side not in b.SIDES or bank.shape != (sum(b.ROLES[side])-300, 5, b.N[side]):
        raise ValueError("Expected native same-domain training bank")
    # One frame per distinct physical example, chosen before packing views.
    rng = np.random.default_rng(SEED)
    ids = np.sort(rng.choice(len(bank), size=FRAMES, replace=False))
    col = 1 + 2 * rng.integers(0, 2, FRAMES)
    j = rng.integers(0, bank.shape[2] // WIDTH, FRAMES)[:, None] * WIDTH + np.arange(WIDTH)
    observed = bank[ids[:, None], col[:, None], j]
    signal = bank[ids[:, None], col[:, None] + 1, j]
    # Same training coordinates as physical_loss: only the uncropped simulation
    # loses 24 tail samples. Metadata is absent at inference.
    if side == "wisig":
        aligned = np.pad(observed[:, 24:], ((0, 0), (0, 24)))
        signal = np.pad(signal[:, 24:], ((0, 0), (0, 24)))
        target = bank[ids, 0]
    else:
        aligned = observed
        target = signal
    return tuple(a.astype(np.complex128) for a in (aligned, signal, target))


def fit_operator(bank, side):
    x, _, target = source_frames(bank, side)
    return solve_operator(x.conj().T @ x, x.conj().T @ target)


def solve_operator(gram, cross):
    ridge = .005 * gram.trace().real / WIDTH
    w = np.linalg.solve(gram + ridge*np.eye(WIDTH), cross)
    if not np.isfinite(w).all():
        raise FloatingPointError("Nonfinite source operator")
    raw = np.ascontiguousarray(w.astype(np.complex64))
    return torch.frombuffer(bytearray(raw.tobytes()), dtype=torch.complex64).view(WIDTH, WIDTH)


class ContextCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("operator", torch.zeros(WIDTH, WIDTH, dtype=torch.complex64))
        self.kernel = nn.Sequential(nn.Conv1d(12, 64, 7, padding=3),
            *[Residual(64, d) for d in (1, 4, 16, 32)], nn.Conv1d(64, 6, 1))
        nn.init.zeros_(self.kernel[-1].weight)
        nn.init.zeros_(self.kernel[-1].bias)

    def estimate(self, aligned):
        return (aligned.reshape(-1, WIDTH) @ self.operator).reshape_as(aligned)

    def forward(self, y, z, timing):
        p = timing.softmax(1)[:, 1:] if timing is not None else y.real.new_zeros(len(y), 1)
        aligned = y + p*(delay(y, -24) - y)
        prior = self.estimate(aligned)
        missing = p * F.pad(torch.ones_like(y.real[:, -24:]), (y.size(1)-24, 0))
        rms = power(y).mean(1, True).clamp_min(1e-12).sqrt()
        residual = prior - z
        inputs = torch.cat([iq(v / rms) for v in (z, aligned, prior, residual, gradient(z))]
                           + [missing[:, None], p[:, :, None].expand(-1, 1, y.size(1))], 1)
        v = self.kernel(inputs).tanh()
        left, center, right = torch.complex(v[:, ::2], v[:, 1::2]).unbind(1)
        return z + center * residual + .25 * (
            left * delay(residual, 1) + right * delay(residual, -1))


class Aperture(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.base = NativeMeasurement("S3")
        self.repeat = RepeatCorrection(bounded=arm in ("A2", "A4"))
        self.context = ContextCorrection() if arm in ("A3", "A4") else None

    def prepare_source(self, src, side, bank):
        if self.context is None:
            return
        if src != b.PARENT / side:
            raise ValueError("Operator and S3 source differ")
        self.context.operator.copy_(fit_operator(bank, side))

    def forward(self, y, *, aux=False, omit=""):
        z, measurement, timing = self.base.recover(
            y, True, omit, None if omit == "repeat" else self.repeat)
        if self.context is not None and omit != "context":
            z = self.context(y, z, timing)
        return (z, measurement, timing) if aux else z

    def optimizer_groups(self):
        groups = [{"params": self.base.parameters()},
                  {"params": self.repeat.parameters(), "lr": .00032}]
        if self.context is not None:
            groups.append({"params": self.context.parameters(), "lr": .00032})
        return groups
