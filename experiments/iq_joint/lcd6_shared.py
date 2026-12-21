"""Shared waveform features for LCD6's TC1, eight spectral and four time editors."""
import copy
import torch
from torch import nn
from torch.nn import functional as F

import action_surface as surface
from branch_impact import orientation
from coherent_consensus import phase_tie
from iq_inverse import delay
from panel import LCD6_SHARED_ARMS as ARMS, LCD6_FIXED_ARMS as FIXED
from pdv_distill import Recovery as Original
from pdv_shared import SharedDirections
from sample_field import rms
from twin_residual import Context, tokens

# Fit family, retain original TC1, retain original 12-editor library.
CONFIG = dict(zip(ARMS, (("wave", False, False), ("feature", False, False),
                         ("feature", True, False), ("feature", False, True),
                         ("identity", False, False), ("identity", True, False)), strict=True))
CONFIG.update(zip(FIXED, (CONFIG["SFX2"], CONFIG["SFX5"]), strict=True))


def decode(x, count):
    b, patches, _ = x.shape
    pairs = x.reshape(b, patches, count, 16, 2).transpose(1, 2).flatten(2, 3)
    return torch.complex(pairs[..., 0], pairs[..., 1])


def summary(h):
    # Eight groups of 16 channels in each of 16 ordered temporal intervals.
    return h.reshape(len(h), 16, -1, 8, 16).mean((2, 4))


def short_stem(a, y, cp, logits, state):
    scale = rms(a)
    u = a/scale
    x = y/rms(y)
    clean, _, shift = logits.softmax(1).split(1, 1)
    obs = x + shift*(delay(x, -24)-x)
    view = torch.stack((u, x, obs, cp/scale, obs-u, u-delay(u, 1)), 1)
    aux = torch.cat((state, clean, shift), 1)
    return torch.cat((tokens(view), aux[:, None].expand(-1, y.size(1)//16, -1)), 2)


class Shared(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(202, 128), *[Context(d) for d in (1, 2, 4, 8)], nn.LayerNorm(128))
        self.terms = nn.Linear(128, 64)
        self.combine = nn.Sequential(nn.Linear(128+96, 128), Context(1), Context(4), nn.LayerNorm(128))
        self.branches = nn.Linear(128, 64)
        # Training-only heads for ordered hidden features, individual IQ changes and TC1 chart.
        self.individual = nn.Linear(128, 12*32)
        self.features = nn.Linear(128, 12*8)
        self.chart = nn.Linear(128, 24)
        for head in (self.terms, self.branches, self.individual):
            nn.init.normal_(head.weight, std=.0002)
            nn.init.zeros_(head.bias)

    def encode(self, y, a, cp, logits, state):
        return self.stem(short_stem(a, y, cp, logits, state))

    def complete(self, h, a, cp, logits):
        clean = logits.softmax(1)[:, :1]
        # Two physically aligned corrections are learned relative to the retained cycle term.
        extra = cp[:, None] + .20*rms(a)[:, None]*(1.-clean[:, None])*decode(self.terms(h), 2)
        return torch.cat((cp[:, None], extra), 1)

    def edit(self, h, y, a, z):
        scale = rms(z)
        local = torch.stack((z/scale, (a-z)/scale, y/rms(y)), 1)
        v = self.combine(torch.cat((h, tokens(local)), 2))
        return .025*scale[:, None]*decode(self.branches(v), 2), v

    def supervision(self, h, v, z):
        candidates = .035*rms(z)[:, None]*decode(self.individual(v), 12)
        latent = self.features(v.reshape(len(v), 16, -1, 128).mean(2)).view(len(v), 16, 12, 8)
        return candidates, latent, self.chart(h.reshape(len(v), 16, -1, 128).mean(2))

    def prune(self, keep_tc, keep_edits):
        del self.individual, self.features, self.chart
        if keep_tc:
            del self.terms
        if keep_edits:
            del self.combine, self.branches


class Prepared:
    """Adapter to reuse the original chart on already evaluated, packet-local terms."""
    apply_coef = staticmethod(lambda a, t, c: a+(t*c[:, :, None]).sum(1))

    def __init__(self, coef, data):
        self.coef, self.data = coef, data

    def represent(self, y, *, details):
        return self.data


def anchor(value, coef, y, a, terms, weights, logits, state):
    cache = Prepared(coef, (a, terms, weights, logits, state))
    _, _, frame, features = surface.chart(cache, y)
    # Preserve the frozen action while differentiating through the rendered frame.
    # The historical RMS descriptor has an undefined derivative at zero radial drift.
    steps = value.decide(value(features.detach()))
    return surface.waveform(surface.move(frame, steps))


def retain(prior, y):
    a = prior.base(y)
    cp, _, logits, state = prior.cycle(y, aux=True)
    clean, _, shift = logits.softmax(1).split(1, 1)
    aligned, coherence = phase_tie(a, cp, shift)
    t = (1.-clean)*coherence*(aligned-a)
    x = (state[:, 7:8]+1.2)/.55
    weights = torch.cat([-(x-c).square() for c in (0., 1., 2.)], 1).softmax(1)
    return a, t, weights, logits, state


class SmallPrior(nn.Module):
    """TC1-only ablation, leaving the entire original editing graph untouched."""
    def __init__(self, prior, network):
        super().__init__()
        self.base, self.cycle = prior.base, prior.cycle
        self.register_buffer("coef", prior.coef)
        self.net = network

    apply_coef = staticmethod(Prepared.apply_coef)

    def represent(self, y, *, details):
        a, cp, w, logits, state = retain(self, y)
        h = self.net.encode(y, a, cp, logits, state)
        return a, self.net.complete(h, a, cp, logits), w, logits, state


class SharedLibrary(nn.Module):
    def __init__(self, tc, network, keep_tc):
        super().__init__()
        self.tc, self.net, self.keep_tc = tc, network, keep_tc
        if not keep_tc:
            del self.tc.prior.wave, self.tc.prior.modes

    def forward(self, y):
        prior = self.tc.prior
        if self.keep_tc:
            a, terms, w, logits, state = prior.represent(y, details=True)
            h = self.net.encode(y, a, terms[:, 0], logits, state)
        else:
            a, cp, w, logits, state = retain(prior, y)
            h = self.net.encode(y, a, cp, logits, state)
            terms = self.net.complete(h, a, cp, logits)
        z = anchor(self.tc.value, prior.coef, y, a, terms, w, logits, state)
        changes, _ = self.net.edit(h, y, a, z)
        strength = orientation(y, z)[0]
        # NRE.baseline only consumes the last candidate.
        fused = z + (1.-strength)*changes[:, 0] + strength*changes[:, 1]
        return z, fused[:, None]


def build(key, n, teacher=None, student=None):
    if key not in CONFIG or n not in (256, 8192):
        raise ValueError("Unexpected shared family or signal aperture")
    model = Original("LCD6", n) if teacher is None else copy.deepcopy(teacher)
    _, keep_tc, keep_edits = CONFIG[key]
    net = Shared() if student is None else copy.deepcopy(student)
    net.prune(keep_tc, keep_edits)
    srk = model.base.parent
    nre = srk.library.base
    tc = nre.base.unit.spectral.base
    if keep_edits:
        tc.prior = SmallPrior(tc.prior, net)
    else:
        nre.base = SharedLibrary(tc, net, keep_tc)
    srk.library = SharedDirections(srk.library)
    return model.eval().requires_grad_(False)
