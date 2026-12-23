"""Packet-local complex subband correction with an optional two-noise consistency fit."""
import torch
from torch import nn

from panel import BAND_REPAIR_ARMS as KEYS

BANDS = 16
PARENTS = ("PGT2", "BTL1")
# Number of bands, packet-conditioned coefficients, pair loss, output fraction.
PLANS = ((1, False, 0., .25), (16, False, 0., .25),
         (16, True, 0., .25), (16, False, .5, .25),
         (16, True, .5, .125), (16, True, .5, .5),
         (16, True, .5, 1.), (16, True, .5, .25))
CONFIG = dict(zip(KEYS, ((parent, *plan) for parent in PARENTS for plan in PLANS), strict=True))


def group_keys(group):
    if group not in range(len(PARENTS)):
        raise ValueError("Unexpected recovery backbone")
    return KEYS[8*group:8*group+8]


def rms(x):
    return x.abs().square().mean(-1, keepdim=True).clamp_min(1.e-12).sqrt()


def align(x, ref):
    cross = (ref*x.conj()).mean(-1, keepdim=True)
    return x * (cross/cross.abs().clamp_min(1.e-12))


def features(y, z):
    # The normalized discrepancy is also the smooth condition variable.
    # An arbitrary packet gain or common phase must not change the correction law.
    u = z/rms(z)
    e = align(y/rms(y), u)-u
    d = e.abs().square().mean(1, keepdim=True).clamp_max(2.) - .5
    pair = torch.fft.fft(torch.stack((u,e), 2), dim=1, norm="ortho")
    return torch.cat((pair, d.unsqueeze(2)*pair), 2)


class Moments:
    """Joint complex ridge fit. Noise pairs share one clean source packet and channel."""
    def __init__(self, device):
        self.gram = torch.zeros(2,BANDS,5,5,device=device,dtype=torch.complex128)
        self.count = self.pairs = 0

    def add(self, y, z, clean, paired):
        if y.shape != z.shape or y.shape != clean.shape or (paired and len(y)%2):
            raise ValueError("Inconsistent source geometry")
        f = features(y,z)
        unit = z/rms(z)
        ref = clean/rms(clean)
        # Use the same phase frame for two draws before differencing the errors.
        c = (ref*unit.conj()).mean(1,keepdim=True)
        phase = c/c.abs().clamp_min(1.e-12)
        target = torch.fft.fft(ref, norm="ortho")-phase*f[:,:,0]
        design = torch.cat((phase[:,:,None]*f,target[:,:,None]),2)

        def cov(a):
            block = a.reshape(len(a),BANDS,-1,5).transpose(0,1).reshape(BANDS,-1,5)
            return block.mH.bmm(block).to(torch.complex128)

        self.gram[0] += cov(design)
        self.count += len(y)
        if paired:
            a,b = design.chunk(2)
            self.gram[1] += cov(a-b)
            self.pairs += len(a)

    def solve(self, plan):
        bands, conditional, penalty, _ = plan
        if not self.count or (penalty and not self.pairs):
            raise ValueError("Missing source observations or pairs")
        gram = self.gram[0]+penalty*self.gram[1]
        if bands == 1:
            gram = gram.sum(0,keepdim=True)
        k = 4 if conditional else 2
        lhs, rhs = gram[:,:k,:k], gram[:,:k,4:]
        energy = lhs.diagonal(dim1=-2,dim2=-1).real
        ridge = .02*(energy+.01*energy.mean().clamp_min(1.e-10))
        c = torch.linalg.solve(.5*(lhs+lhs.mH)+torch.diag_embed(ridge),rhs)
        if not torch.isfinite(c).all():
            raise ValueError("Nonfinite subband solution")
        return torch.view_as_real(c.squeeze(-1).to(torch.complex64)).contiguous()


class Subband(nn.Module):
    def __init__(self, key, backbone, n):
        super().__init__()
        self.key, self.backbone, self.n = key, backbone, n
        _, bands, conditional, _, self.mix = CONFIG[key]
        self.coeff = nn.Parameter(torch.zeros(bands, 4 if conditional else 2, 2),requires_grad=False)

    def correct(self, z, f):
        c = torch.view_as_complex(self.coeff)
        v = f[:,:,:c.shape[1]].reshape(len(z),len(c),-1,c.shape[1])
        residual = (v*c[None,:,None,:]).sum(-1).flatten(1)
        delta = torch.fft.ifft(residual, norm="ortho")
        # Keep the complex scale of the backbone. Bound the per-packet displacement.
        unit = z/rms(z)
        delta = delta-unit*(unit.conj()*delta).mean(1,keepdim=True)
        return z+self.mix*delta*rms(z)*(.12/rms(delta)).clamp_max(1.)

    def forward(self, y):
        if y.ndim!=2 or y.shape[1]!=self.n or y.dtype!=torch.complex64:
            raise ValueError("Wrong native complex IQ")
        z = self.backbone(y)
        return self.correct(z,features(y,z))


@torch.no_grad()
def grouped(models,y):
    first = next(iter(models.values()))
    if any(k!=m.key or CONFIG[k][0]!=CONFIG[first.key][0] for k,m in models.items()):
        raise ValueError("Incompatible frozen backbones")
    z = first.backbone(y)
    f = features(y,z)
    return {k:m.correct(z,f) for k,m in models.items()}
