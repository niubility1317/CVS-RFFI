"""Frozen in-domain spectral profiles and optional phase-aligned conjugate correction."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import bindings as b
from iq_inverse import power
from spectral import SpectralInnovation
from intervention import Intervened, intervention_loss, SEED, STEPS

RUN = "20261215-phase1-iq-profile-wisig-lora-m8-r16"
ARMS = ("M1", "M2", "M3", "M4")
PROFILE_PACKETS = 1024
EDGES = (0., .0625, .125, .25, .50001)


def normalize_bins(a):
    return a / a.sum(-1, keepdim=True).clamp_min(1e-20)


def packet_profiles(x, grad):
    """Frequency distribution of energy and squared local margin sensitivity."""
    window = torch.sin((torch.arange(256, device=x.device)+.5)*math.pi/256)
    def stft(v):
        f = torch.fft.fft(F.pad(v,(128,128)).unfold(1,256,128)*window, norm="ortho")
        return torch.fft.fftshift(f, dim=-1)
    energy = power(stft(x))
    sensitivity = energy * power(stft(grad))
    return normalize_bins(energy.sum(1)), normalize_bins(sensitivity.sum(1))


def fit_profiles(side, bank, reader, project):
    nL, nU = b.ROLES[side]
    if bank.shape != (nL+nU-300, 5, b.N[side]):
        raise ValueError("Expected native training pairs")
    rng = np.random.default_rng(SEED)
    ids = np.sort(rng.choice(np.arange(nL,len(bank)), PROFILE_PACKETS, replace=False))
    result = []
    for k in range(0,len(ids),16):
        x = b.tensor(bank[ids[k:k+16],0]).requires_grad_(True)
        logits, _ = b.forward(reader, project(x), side)
        first, second = logits.topk(2,1).values.unbind(1)
        grad, = torch.autograd.grad((first - second).sum(), x)
        p, q = packet_profiles(x.detach(), grad)
        result.append(torch.stack((p,q),1))
    profiles = normalize_bins(torch.cat(result).mean(0))
    if not torch.isfinite(profiles).all() or profiles.sum(1).amin() < .99:
        raise ValueError("Invalid spectral profile")
    return profiles


@torch.no_grad()
def attenuation_probe(side, x, reader, exact):
    """Source-only intervention using the actual reader DSP; no held tokens enter training."""
    n = x.size(1)
    f = torch.fft.fftfreq(n, device=x.device).abs()
    masks = torch.stack([(f >= lo) & (f < hi) for lo,hi in zip(EDGES, EDGES[1:])])
    totals = x.real.new_zeros(4,4)
    for batch in x.split(16):
        orig, h = b.forward(reader, exact(batch), side)
        t = torch.fft.fft(batch, norm="ortho")
        p = normalize_bins(power(t))
        for i,mask in enumerate(masks):
            v = torch.fft.ifft(t * (1. - .5*mask), norm="ortho")
            v = v * (power(batch).sum(1,True)/power(v).sum(1,True).clamp_min(1e-10)).sqrt()
            logits, state = b.forward(reader, exact(v), side)
            totals[i,0] += p[:,mask].sum()
            totals[i,1] += (orig.argmax(1) != logits.argmax(1)).sum()
            totals[i,2] += (1.-F.cosine_similarity(state,h)).sum()
            totals[i,3] += F.kl_div(logits.log_softmax(1), orig.softmax(1), reduction="sum")
    return [dict(energy_fraction=float(e/len(x)), changes=int(c), feature_drift=float(d/len(x)),
                 kl=float(k/len(x))) for e,c,d,k in totals]


def calibrate(side, ref, exact, project, bank):
    folder = b.RUNS / RUN / side
    profiles = fit_profiles(side, bank, ref, project)
    b.save(folder/"train_profile.json", dict(side=side, n=PROFILE_PACKETS, seed=SEED,
           source=str(b.PARENT/side), reader=2026092701 if side=="wisig" else 2026092702,
           power=profiles[0].tolist(), sensitivity=profiles[1].tolist()))
    held = b.tensor(b.roles(side, "U_s")[0][b.held_ids(side)])
    held = held/power(held).mean(1,True).sqrt()
    bands = attenuation_probe(side, held, ref, exact)
    b.save(folder/"band_probe.json", dict(side=side, n=len(held), bands=bands))
    print("SOURCE_BANDS", side, bands, flush=True)


def mirror(f):
    # Centered 256-bin DFT: index -k modulo 256, with conjugation.
    return f.flip(-1).roll(1,-1).conj()


class ProfileFilter(SpectralInnovation):
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__("J2")
        self.sensitive = arm in ("M2","M4")
        self.use_mirror = arm in ("M3","M4")
        self.register_buffer("density", torch.ones(256))
        self.register_buffer("importance", torch.ones(256))
        self.adapt = nn.Conv2d(6,12,1)
        nn.init.zeros_(self.adapt.weight)
        nn.init.zeros_(self.adapt.bias)
        if self.use_mirror:
            self.image = nn.Conv2d(32,2,1)
            nn.init.zeros_(self.image.weight)
            nn.init.zeros_(self.image.bias)

    def set_profile(self, side, meta):
        reader = {"wisig":2026092701, "lora":2026092702}[side]
        if (meta["side"],meta["reader"],meta["source"],meta["seed"],meta["n"]) != (
                side,reader,str(b.PARENT/side),SEED,PROFILE_PACKETS):
            raise ValueError("Mismatched profile provenance")
        density = torch.tensor(meta["power"]) * 256
        self.density.copy_(density)
        self.importance.copy_(torch.tensor(meta["sensitivity"]) * 256 if self.sensitive else density)

    def one(self, z, own, peer, role):
        feats = self.feature_maps(z, own, peer, role)
        scale = (self.density + 1e-5).log().expand_as(own.real)
        relative = (self.importance + 1e-5).log().expand_as(scale) - scale
        # Rotate a mirrored residual into the phase frame of the local reference.
        prior = z + peer
        phase_pair = prior * mirror(prior).conj()
        phase = phase_pair / (power(phase_pair) + 1e-9).sqrt()
        image = phase * mirror(own)
        corr = own*image.conj()/((power(own)+1e-6)*(power(image)+1e-6)).sqrt()
        aux = torch.stack((scale, relative, feats[:,1]-scale, (power(image)+1e-6).log(),
                           corr.real,corr.imag),1)
        h = feats + self.adapt(aux)
        for block in list(self.transfer.children())[:-1]:
            h = block(h)
        direct = .45 * self.transfer[-1](h).tanh()
        result = own * torch.complex(direct[:,0],direct[:,1])
        if self.use_mirror:
            extra = .15 * self.image(h).tanh()
            result = result + image * torch.complex(extra[:,0],extra[:,1])
        return self.synthesize(result)


class ProfileDual(Intervened):
    def __init__(self, arm):
        super().__init__("E1")
        self.context.spectral = ProfileFilter(arm)

    def prepare_source(self, src, side, bank):
        super().prepare_source(src, side, bank)
        self.context.spectral.set_profile(side, b.read(b.RUNS/RUN/side/"train_profile.json"))


def profile_loss(net, arm, ref, project, x, y, signal, offset, side):
    return intervention_loss(net, "E1", ref, project, x, y, signal, offset, side)
