"""Predict the forward response from raw IQ; use the exact adjoint and a learned prior."""
import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_direct_inverse as direct


TAG = "PAWR_FORWARD_CG"
VARIANTS = ("one", "three", "prior")
RIDGE = .15
TAPS = direct.TAPS


def forward_map(x, kernel):
    # kernel indexes the receiving instant; zero extension outside the measured packet.
    r = TAPS//2
    block = F.pad(x, (r, r)).unfold(-1, TAPS, 1)
    return x+(block*kernel).sum(-1)


def adjoint(y, kernel):
    entries = y.unsqueeze(-1)*kernel.conj()
    r = TAPS//2
    # Fold the complex transpose explicitly for real and imaginary parts.
    def fold(z):
        return F.fold(z.transpose(1, 2).contiguous(), (1, y.shape[-1]),
                      (1, TAPS), padding=(0, r))[:, 0, 0]
    return y+torch.complex(fold(entries.real), fold(entries.imag))


def inner(x, y):
    return (x.conj()*y).real.mean(-1, True)


def solve(obs, kernel, prior, steps):
    """Minimize ||A x - obs||² + RIDGE ||x - prior||², initialized at obs."""
    estimate = obs
    residual = adjoint(obs-forward_map(estimate, kernel), kernel)+RIDGE*(prior-estimate)
    direction = residual
    power = inner(residual, residual)
    for i in range(steps):
        mapped = forward_map(direction, kernel)
        product = adjoint(mapped, kernel)+RIDGE*direction
        alpha = power/inner(direction, product).clamp_min(1.e-14)
        estimate = estimate+alpha*direction
        if i+1 < steps:
            residual = residual-alpha*product
            updated = inner(residual, residual)
            direction = residual+(updated/power.clamp_min(1.e-14))*direction
            power = updated
    return estimate


class Prior(nn.Module):
    """Local phase-equivariant complex prior using within-packet correlation features."""
    def __init__(self):
        super().__init__()
        self.body = direct.sync.base.stack(11, 48, (1, 2, 4, 8, 16))
        self.read = nn.Conv1d(48, 2, 1)
        nn.init.zeros_(self.read.bias)
        nn.init.normal_(self.read.weight, std=.015)

    def forward(self, x):
        radius = direct.r.rms(x)
        z = x/radius
        fields = [z.abs()]
        for lag in (1, 2, 4, 8, 16):
            a = z*direct.adjacent(z, lag).conj()
            fields.extend((a.real.asinh(), a.imag.asinh()))
        a, b = self.read(self.body(torch.stack(fields, 1))).unbind(1)
        rotation = z/z.abs().clamp_min(.08)
        return x+.2*radius*rotation*torch.complex(a, b)


class Inverse(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in VARIANTS:
            raise ValueError("Unknown solver")
        self.mode = mode
        self.channel = direct.ChannelPath()
        self.noise = direct.NoisePath()
        self.center = Prior() if mode == "prior" else nn.Identity()

    def forward(self, y):
        kernel = self.channel(y)
        n = self.noise(y)
        obs = y+n
        anchor = self.center(obs)
        wave = solve(obs, kernel, anchor, 1 if self.mode == "one" else 3)
        return wave-obs, n, kernel, anchor

    def interventions(self, y, active):
        a, n, kernel, _ = self(y)
        single = solve(y, kernel, self.center(y), 1 if self.mode == "one" else 3)-y
        amount = (a+n).abs().square().mean(-1, True).sqrt()
        fields = torch.stack((a+n, single, n, a, direct.at_dose(single, amount), direct.at_dose(n, amount)), 1)
        updates = fields*active[:, None, None]
        return y[:, None]+updates, updates


def loss(model, y, signal, target):
    a, n, kernel, prior = model(y)
    scale = direct.r.rms(y)
    def energy(value):
        return (value/scale).abs().square().mean()
    objective = direct.paired_objective(a, n, y, signal, target, True)
    # The teacher here is the paired noiseless signal, never the recognition model.
    objective = objective+.3*energy(forward_map(target, kernel)-signal)
    if model.mode == "prior":
        objective = objective+.1*energy(prior-target)
    return objective


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("scan",))
    ap.add_argument("side", choices=("wisig", "lora"))
    ap.add_argument("project", type=Path)
    ap.add_argument("run", type=Path)
    cfg = ap.parse_args()
    destination = cfg.run/cfg.side
    if any(destination.glob("*.pt")) or any(destination.glob("*.json")):
        raise FileExistsError("Existing output")
    direct.run(cfg.project, cfg.side, destination, variants=VARIANTS, network=Inverse, criterion=loss, tag=TAG)
    print(TAG+"_U_COMPLETE", cfg.side, flush=True)
