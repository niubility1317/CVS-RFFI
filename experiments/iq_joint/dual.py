"""Matched-capacity two-filter controls. Both contexts are available to the kernel."""
import torch
from torch import nn
from torch.nn import functional as F

from aperture import Aperture, WIDTH, SEED, STEPS
from iq_inverse import power, iq, gradient, delay, Residual

RUN = "20261215-phase1-iq-dual-wisig-lora-m8-r10"
ARMS = ("C1", "C2", "C3", "C4")


def remove_overlap(raw, predicted):
    """Local complex projection, regularized where neither correction is reliable."""
    cross = raw * predicted.conj()
    stats = torch.stack((cross.real, cross.imag, power(predicted), power(raw)), 1)
    a, b, g, r = F.avg_pool1d(stats, 17, stride=1, padding=8,
                              count_include_pad=False).unbind(1)
    proj = torch.complex(a, b) / (g + .001*r + 1e-8)
    return raw - proj * predicted


def filter3(coeff, delta):
    left, center, right = coeff.unbind(1)
    return center * delta + .25 * (left * delay(delta, 1) + right * delay(delta, -1))


class DualCorrection(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.spectral = None
        self.register_buffer("operator", torch.zeros(WIDTH, WIDTH, dtype=torch.complex64))
        self.kernel = nn.Sequential(nn.Conv1d(14, 64, 7, padding=3),
            *[Residual(64, d) for d in (1, 4, 16, 32)], nn.Conv1d(64, 12, 1))
        nn.init.zeros_(self.kernel[-1].weight)
        nn.init.zeros_(self.kernel[-1].bias)

    def basis(self, raw, predicted):
        if self.arm == "C1":
            return raw, raw.conj()
        if self.arm == "C2":
            return predicted, predicted.conj()
        if self.arm == "C3":
            return predicted, raw
        return predicted, remove_overlap(raw, predicted)

    def components(self, y, z, timing, *, skip_spectral=False, adapter=None):
        p = timing.softmax(1)[:, 1:] if timing is not None else y.real.new_zeros(len(y), 1)
        aligned = y + p * (delay(y, -24) - y)
        prior = (aligned.reshape(-1, WIDTH) @ self.operator).reshape_as(y)
        missing = p * F.pad(torch.ones_like(y.real[:, -24:]), (y.size(1)-24, 0))
        rms = power(y).mean(1, True).clamp_min(1e-12).sqrt()
        raw, predicted = aligned - z, prior - z
        features = torch.cat([iq(v / rms) for v in (z, aligned, prior, raw, predicted, gradient(z))]
                             + [missing[:, None], p[:, :, None].expand(-1, 1, y.size(1))], 1)
        v = (self.kernel(features) if adapter is None else self.kernel(features,adapter=adapter)).tanh()
        a, b = torch.complex(v[:, ::2], v[:, 1::2]).chunk(2, dim=1)
        first, second = self.basis(raw, predicted)
        d1, d2 = filter3(a, first), filter3(b, second)
        if self.spectral is not None and not skip_spectral:
            u, v = self.spectral(z / rms, predicted / rms, raw / rms)
            d1, d2 = d1 + rms * u, d2 + rms * v
        return d1, d2

    def forward(self, y, z, timing, omit="", *, adapter=None):
        # The kernel sees both contexts even when a single output contribution is removed.
        d1, d2 = self.components(y, z, timing, skip_spectral=omit == "spectral",adapter=adapter)
        if omit != "primary":
            z = z + d1
        if omit != "secondary":
            z = z + d2
        return z


class Dual(Aperture):
    def __init__(self, arm):
        super().__init__("A1")
        self.context = DualCorrection(arm)

    def forward(self, y, *, aux=False, omit=""):
        z, measurement, timing = self.base.recover(
            y, True, omit, None if omit == "repeat" else self.repeat)
        if omit != "context":
            z = self.context(y, z, timing, omit)
        return (z, measurement, timing) if aux else z
