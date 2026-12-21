"""Deployable R149 LCF1 paths. Only the same-side source checkpoint supplies weights."""
import copy

import torch
from torch import nn
from torch.nn import functional as F

from complex_wave import analysis, complex_conv, native_inputs, orthogonal, rms, spectral_inputs
from direct_paired import project
from local_fusion import Recovery as Original
from panel import LCF_PRUNE_ARMS as ARMS


def narrow(pair):
    """Keep the top half by the product of incoming and outgoing norms."""
    left, _, right = pair
    width = left.out_features // 2
    score = left.weight.norm(dim=1) * right.weight.norm(dim=0)
    keep = score.topk(width).indices.sort().values
    a = nn.Linear(left.in_features, width)
    b = nn.Linear(width, right.out_features)
    with torch.no_grad():
        a.weight.copy_(left.weight[keep])
        a.bias.copy_(left.bias[keep])
        b.weight.copy_(right.weight[:, keep])
        b.bias.copy_(right.bias)
    return nn.Sequential(a, nn.SiLU(), b)


class Temporal(nn.Module):
    """Retain spectral context, but do not synthesize the unused frequency correction."""
    def __init__(self, field, slim):
        super().__init__()
        self.register_buffer("window", field.window.clone())
        for name in ("spectral", "temporal", "condition", "mixer", "stationary", "innovation"):
            block = getattr(field, name)
            reduce = slim and name in ("stationary", "innovation")
            setattr(self, name, narrow(block) if reduce else copy.deepcopy(block))

    def forward(self, y, a):
        u, d, signals, basis = native_inputs(y, a)
        spec = spectral_inputs(analysis(u, self.window), analysis(d, self.window))
        stable = self.stationary(self.spectral(spec).flatten(1))
        h = self.temporal(signals)
        instant = self.innovation(F.adaptive_avg_pool1d(h, 16).flatten(1))
        hidden = h + self.condition(torch.cat((stable, instant), 1))[:, :, None]
        local = orthogonal((complex_conv(self.mixer(hidden)) * basis).sum(1), u)
        # Preserve the original two-column solver layout. Columns are independent.
        delta = .02 * rms(a) * local
        return a + project(a, torch.stack((torch.zeros_like(delta), delta), 1))[:, 1]


class Recovery(nn.Module):
    def __init__(self, key, n, source=None):
        super().__init__()
        if key not in ARMS or n not in (256, 8192):
            raise ValueError("Unexpected pruning arm or input length")
        if source is None:
            source = Original("LCF1", n)
        self.slim = key != ARMS[0]
        self.n = n
        # SRK1 calls NRE.baseline(estimate=False), which only needs sensor 1.
        path = source.parent.parent.library.base
        self.base = copy.deepcopy(path if self.slim else source.parent)
        nre = self.base if self.slim else self.base.parent.library.base
        nre.head[0] = nn.Identity()
        self.base.requires_grad_(False).eval()
        self.field = Temporal(source.editor.field, self.slim)

    @torch.no_grad()
    def anchor(self, y):
        if y.ndim != 2 or y.size(1) != self.n or y.dtype != torch.complex64:
            raise ValueError("Expected native complex64 packets")
        return self.base.baseline(y) if self.slim else self.base(y)

    def forward(self, y):
        return self.field(y, self.anchor(y))


def loss(student, target, anchor, clean, side, ref, transform, protect):
    # Normalize against the same packet, never other test packets.
    wave = ((student - target) / rms(anchor)).abs().square().mean() * 1.e4
    if not protect:
        return wave
    from bindings import forward
    from fingerprint_preserve import margin

    def logits(x):
        return torch.cat([forward(ref, transform(t), side)[0] for t in x.split(48)])

    with torch.no_grad():
        confidence, label = logits(clean).softmax(1).max(1)
        before = margin(logits(target), label)
        base = margin(logits(anchor), label)
        # Anchor-correct observations and both partners of a noisy pair that
        # disagree about the clean decision receive extra protection.
        recover = (base > 0) & (before <= 0)
        a, b = (before[:72] > 0).chunk(2)
        unstable = F.pad((a != b).float().repeat(2), (0, 2))
        weight = confidence * (1. + 2. * recover.float() + unstable)
        floor = torch.maximum(base, before).clamp(0., 2.)
    after = margin(logits(student), label)
    benefit = F.softplus(-after) - F.softplus(-before)
    injury = F.relu(floor - after - .015) * (floor > 0)
    return wave + .3 * (weight * benefit).mean() + .4 * (confidence * injury).mean()
