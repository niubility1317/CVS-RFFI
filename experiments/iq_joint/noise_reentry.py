"""Blind single-packet noise removal before restoration or in restored coordinates."""
import torch
from torch import nn
from torch.nn import functional as F
from panel import REENTRY_ARMS as ARMS
from branch_impact import Library
from iq_inverse import power,delay
from risk_field import FOLDS
from sample_field import Field,detail_input,rms,UNITS,WIDTH,PATCH

KINDS=("full","inside","outside","agreement")
RULES=("second","quarter","transport","consistent")


def design(key):
    if key not in ARMS:
        raise ValueError("Unknown reentry rule")
    k,j=divmod(ARMS.index(key),4)
    return KINDS[k],RULES[j]


def first(key):
    design(key)
    return ARMS[ARMS.index(key)&~3]


def group(key):
    i=ARMS.index(first(key))
    return ARMS[i:i+4]


def support(z):
    # The estimator only sees the current denoised proposal, never the exact simulator.
    energy=power(torch.fft.fft(z,norm="ortho"))
    values,ids=energy.sort(1,descending=True)
    keep=values.cumsum(1)-values<.99*values.sum(1,True)
    return torch.zeros_like(keep).scatter_(1,ids,keep)


def split(noise,mask):
    return torch.fft.ifft(torch.fft.fft(noise,norm="ortho")*mask,norm="ortho")


def agreement(a,b):
    x=torch.fft.fft(a,norm="ortho")
    y=torch.fft.fft(b,norm="ortho")
    p=(power(x)+power(y)).mean(0)
    cross=(x.mean(0)*y.mean(0).conj()).real
    return (2*cross/p.clamp_min(1.e-12)).clamp(0.,1.)


def select(kind,y,ordinary,paired):
    noise=ordinary.mean(0)
    if kind=="full":
        return noise
    if kind=="agreement":
        return split(noise,agreement(ordinary,paired))
    if kind not in ("inside","outside"):
        raise ValueError("Invalid spectral partition")
    inside=split(noise,support(y-noise))
    return inside if kind=="inside" else noise-inside


def map_noise(y,z,n):
    # Fit a common delay, complex gain and drift to y -> z and apply that very
    # same operator to n. Fitting n directly to z would erase matched signal.
    def fit(u,v,drift):
        c=z*u.conj()
        # A fixed separation cancels the unknown amplitude weights. Two
        # block means would have different effective times on a fading burst.
        slope=(c[:,64:]*c[:,:-64].conj()).sum(1,True)
        omega=torch.angle(slope)/64. if drift else torch.zeros_like(slope.real)
        phase=omega*torch.arange(z.size(1),device=z.device)
        carrier=torch.complex(phase.cos(),phase.sin())
        gain=(c*carrier.conj()).sum(1,True)/power(u).sum(1,True).clamp_min(1.e-7)
        h=carrier*gain
        return power(z-h*u).sum(1,True),h*v
    def best(u,v):
        a,x=fit(u,v,True)
        b,w=fit(u,v,False)
        return torch.minimum(a,b),torch.where(a<b,x,w)
    a,direct=best(y,n)
    b,shifted=best(delay(y,-24),delay(n,-24))
    return torch.where(b<a,shifted,direct)


def consistency(repeated,expected):
    # Continuous local support, including the relative magnitudes of both steps.
    a=repeated.reshape(len(repeated),-1,64)
    b=expected.reshape_as(a)
    denom=(power(a)+power(b)).sum(2)
    value=2.*(a*b.conj()).real.sum(2)/denom.clamp_min(1.e-12)
    return F.interpolate(value.clamp(0.,1.)[:,None],size=repeated.size(1),
                         mode="linear",align_corners=False)[:,0]


def combine(rule,z,q,t):
    if rule=="second":
        return q
    if rule=="quarter":
        return z+.25*(q-z)
    if rule=="transport":
        return z-t
    if rule=="consistent":
        return z+consistency(q-z,-t)*(q-z)
    raise ValueError("Unknown step")


class Sensor(nn.Module):
    """Keep only the trained full-resolution decoder, with no candidate ranking path."""
    def __init__(self,source):
        super().__init__()
        if not source.ordered:
            raise ValueError("Expected an ordered source field")
        self.stem=source.stem
        self.blocks=source.blocks
        self.decode=source.decode

    def forward(self,raw):
        h=self.stem(raw.flatten(0,1)[None].expand(FOLDS,-1,-1))
        h=self.blocks(h.reshape(FOLDS,len(raw),-1,WIDTH))
        decoded=self.decode(F.layer_norm(h,(WIDTH,)).flatten(1,2))
        waves=decoded.reshape(FOLDS,len(raw),-1,2,PATCH,2).transpose(2,3)
        return torch.view_as_complex(waves.contiguous()).flatten(3).unbind(2)


class Recovery(nn.Module):
    def __init__(self,key,n):
        super().__init__()
        self.key=key
        design(key)
        self.base=Library(n)
        self.head=nn.ModuleList([Sensor(Field("SFD3")),Sensor(Field("SFD9"))])
        self.eval().requires_grad_(False)

    def baseline(self,y,*,estimate=False):
        z,c=self.base(y)
        p=c[:,-1]
        inp=detail_input(y,z,p,True)
        paired,d=self.head[1](inp)
        out=p+rms(p)*d.mean(0)/UNITS
        if not estimate:
            return out
        ordinary=self.head[0](inp)[0]
        scale=rms(y)[None]
        return out,ordinary*scale,paired*scale

    def components(self,y,kind):
        z,ordinary,paired=self.baseline(y,estimate=True)
        removed=select(kind,y,ordinary,paired)
        second=self.baseline(y-removed)
        return z,second,map_noise(y,z,removed),removed,ordinary,paired

    def forward(self,y,*,omit=""):
        if omit=="anchor":
            return self.base.unit.spectral.base(y)
        if omit=="prior":
            return self.baseline(y)
        kind,rule=design(self.key)
        if rule=="transport":
            z,ordinary,paired=self.baseline(y,estimate=True)
            return z-map_noise(y,z,select(kind,y,ordinary,paired))
        return combine(rule,*self.components(y,kind)[:3])
