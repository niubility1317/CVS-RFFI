"""Suppress noise-sensitive modes of a single packet's even perturbation response."""
import torch
from torch import nn
from paired_curvature import rms,noise_scale,directions,SEED,PARENT
from noise_extrapolation import agreement
from panel import ODD_PROBE_ARMS as KEYS

CONFIG = dict(zip(KEYS,((False,False),(True,False),(False,True),(True,True)),strict=True))
PERIOD = {256:20,8192:1024}


def group_keys(i):
    if i!=0:
        raise ValueError("One simultaneous probe bank")
    return KEYS


def tangent(z,d,slope):
    u = z/rms(z)
    d = d-u*(d*u.conj()).mean(-1,True)
    if slope:
        t = torch.linspace(-1.,1.,z.size(1),device=z.device)
        t = t-(u.abs().square()*t).mean(1,True)
        axis = 1j*u*t
        d = d-axis*(d*axis.conj()).real.mean(1,True)/axis.abs().square().mean(1,True).clamp_min(1.e-10)
    return d


def contract(step,odd):
    """Estimate the covariance across repetitions within each packet only."""
    n = step.size(1)
    p = PERIOD[n]
    m = n//p
    width = m*p

    def block(x,h):
        h = h.reshape(len(x),2,m,p).transpose(1,2).reshape(len(x),m,2*p)
        if x.device.type=="cpu":
            gram = (h.unsqueeze(2)*h.conj().unsqueeze(1)).mean(3)
        else:
            gram = (h@h.mH)/(2*p)
        lam = gram.diagonal(dim1=1,dim2=2).real.mean(1).clamp_min(1.e-10)
        system = torch.eye(m,device=x.device,dtype=x.dtype)+gram/lam[:,None,None]
        return torch.linalg.solve(system,x.reshape(len(x),m,p)).flatten(1)
    first = block(step[:,:width],odd[:,:,:width])
    if width==n:
        return first
    last = block(step[:,-width:],odd[:,:,-width:])
    offset = n-width
    return torch.cat((first[:,:offset],.5*(first[:,offset:]+last[:,:-offset]),last[:,-offset:]),1)


def probe(backbone,y,vectors,anchor=None):
    if (y.ndim!=2 or y.dtype!=torch.complex64 or y.size(1) not in PERIOD
            or vectors.shape!=(2,y.size(1))):
        raise ValueError("Expected one native wave per input row")
    sigma = noise_scale(y)
    p,r = (vectors*sigma[:,None]).unbind(1)
    waves = (y+p,y-p,y+r,y-r)
    if anchor is None:
        waves = (y,*waves)
    pieces = torch.cat(waves).split(48 if y.size(1)==8192 else 512)
    outputs = torch.cat([backbone(x) for x in pieces]).chunk(len(waves))
    if anchor is None:
        z,a,b,c,d = outputs
    else:
        z = anchor
        a,b,c,d = outputs
    scale = rms(z)
    f,g = [tangent(z,.5*(i+j)-z,False) for i,j in ((a,b),(c,d))]
    odd = torch.stack([tangent(z,.5*(i-j),False)/scale for i,j in ((a,b),(c,d))],1)
    weight = agreement(f,g,scale)
    step = .5*(f+g)
    raw = -weight*step/scale
    return z,step,weight,sigma/rms(y),raw,odd


def evaluate(measured,keys):
    z,step,weight,relative,raw,odd = measured
    smooth = contract(raw,odd) if any(CONFIG[k][1] for k in keys) else None
    shrink = relative.square()/(relative.square()+.04**2)
    out = {}
    for k in keys:
        slope,denoise = CONFIG[k]
        delta = tangent(z,smooth if denoise else raw,slope)
        out[k] = z+rms(z)*shrink*delta/(1.+(rms(delta)/.04).square()).sqrt()
    return out


class Recovery(nn.Module):
    def __init__(self,key,backbone,n):
        super().__init__()
        if key not in KEYS or n not in PERIOD:
            raise ValueError("Invalid model or input length")
        self.key,self.n,self.backbone = key,n,backbone
        self.register_buffer("vectors",directions(n))

    def forward(self,y):
        return evaluate(probe(self.backbone,y,self.vectors),(self.key,))[self.key]


@torch.no_grad()
def grouped(models,y):
    m = next(iter(models.values()))
    return evaluate(probe(m.backbone,y,m.vectors),tuple(models))
