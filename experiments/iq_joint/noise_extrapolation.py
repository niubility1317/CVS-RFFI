"""Variance-axis extrapolation of frozen packet recovery. No reader at inference."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from paired_curvature import PARENT,SEED,directions,rms,noise_scale
from panel import NOISE_EXTRAPOLATION_ARMS as KEYS

# Quadratic variance response, clean-input protection by relative perturbation energy.
CONFIG = dict(zip(KEYS,((False,False),(True,False),(False,True),(True,True)),strict=True))


def group_keys(i):
    if i!=0:
        raise ValueError("Only one simultaneous probe group")
    return KEYS


def agreement(a,b,scale):
    def local(u):
        return F.avg_pool1d(u[:,None],33,1,16,count_include_pad=False)[:,0]
    d = local(a.abs().square()+b.abs().square())+1.e-9*scale.square()
    return (local(2*(a*b.conj()).real)/d).clamp(0.,1.)


def response(d1,d2,trust,quadratic):
    # At added variances 1 and 2, b=(d2-2*d1)/2. Going to -1 adds 2*b
    # to the linear extrapolate. Downweight this term when local slopes conflict.
    if quadratic:
        return -d1+trust*(d2-2*d1)
    return -d1


def probe(backbone,y,vectors):
    if (y.ndim!=2 or y.dtype!=torch.complex64 or y.size(1) not in (256,8192)
            or vectors.shape!=(2,y.size(1))):
        raise ValueError("Expected a native complex observation")
    sigma = noise_scale(y)
    p,r = (vectors*sigma[:,None]).unbind(1)
    a,b = p*math.sqrt(2.),r*math.sqrt(2.)
    block = 48 if y.size(1)==8192 else 512
    bank = torch.cat((y,y+p,y-p,y+r,y-r,y+a,y-a,y+b,y-b))
    results = torch.cat([backbone(part) for part in bank.split(block)])
    z,*perturbed = results.chunk(9)
    unit = z/rms(z)
    def pair(plus,minus):
        d = (plus+minus)*.5-z
        return d-unit*(d*unit.conj()).mean(1,True)
    f,g,h,j = [pair(*perturbed[i:i+2]) for i in (0,2,4,6)]
    d1,d2 = (f+g)*.5,(h+j)*.5
    angular = agreement(f,g,rms(z))
    scale = agreement(d1,.5*d2,rms(z))
    reliable = angular*scale
    return z,d1,reliable,sigma/rms(y),d2,scale


def evaluate(measured,keys):
    z,d1,reliable,relative,d2,scale = measured
    output = {}
    for k in keys:
        quadratic,guarded = CONFIG[k]
        d = reliable*response(d1,d2,scale,quadratic)
        # Bound step size, and protect clean inputs with a noise-floor-dependent gain.
        value = d/(1.+(rms(d)/(.04*rms(z))).square()).sqrt()
        if guarded:
            value = value*relative.square()/(relative.square()+.04**2)
        output[k] = z+value
    return output


class Recovery(nn.Module):
    def __init__(self,key,backbone,n):
        super().__init__()
        if n not in (256,8192) or key not in KEYS:
            raise ValueError("Unknown extrapolation model")
        self.n,self.key,self.backbone = n,key,backbone
        self.register_buffer("vectors",directions(n))

    def forward(self,y):
        return evaluate(probe(self.backbone,y,self.vectors),(self.key,))[self.key]


@torch.no_grad()
def grouped(models,y):
    model = next(iter(models.values()))
    return evaluate(probe(model.backbone,y,model.vectors),models)
