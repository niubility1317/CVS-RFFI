"""Single-packet antithetic probes for smoothing and noise-bias extrapolation."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from panel import PAIRED_CURVATURE_ARMS as KEYS

PARENT = "BTL1"
SEED = 2026122419
CONFIG = dict(zip(KEYS,((1,False),(1,True),(-1,False),(-1,True)),strict=True))


def group_keys(group):
    if group!=0:
        raise ValueError("Expected one shared probe group")
    return KEYS


def rms(x):
    return x.abs().square().mean(-1,True).clamp_min(1.e-20).sqrt()


def directions(n):
    rng = torch.Generator(device="cpu").manual_seed(SEED+n)
    samples = torch.randn(2,n,dtype=torch.complex64,generator=rng)
    return samples/rms(samples)


def noise_scale(y):
    # Lower-quartile spectral energy is a scale proxy, not an observed noise label.
    band = torch.fft.fft(y,norm="ortho").abs().square().sort(1).values
    index = y.size(1)//4-1
    proxy = (band[:,index:index+1]/(-math.log(.75))).sqrt()
    return torch.minimum(proxy,.2*rms(y))


def probe(backbone,y,vectors):
    if (y.ndim!=2 or y.dtype!=torch.complex64 or y.size(1) not in (256,8192)
            or vectors.shape!=(2,y.size(1))):
        raise ValueError("Expected one native observation per row")
    scale = noise_scale(y)
    p,r = (vectors*scale[:,None]).unbind(1)
    wave = torch.cat((y,y+p,y-p,y+r,y-r))
    block = 48 if y.size(1)==8192 else 512
    z,a,b,c,d = torch.cat([backbone(t) for t in wave.split(block)]).chunk(5)
    # Antithetic pairs cancel the odd response, including the identity path.
    parts = torch.stack(((a+b)*.5-z,(c+d)*.5-z),1)
    u = z/rms(z)
    residual = parts-u[:,None]*(parts*u[:,None].conj()).mean(-1,True)
    left,right = residual.unbind(1)
    def local(x):
        return F.avg_pool1d(x[:,None],33,1,16,count_include_pad=False)[:,0]
    agreement = local(2*(left*right.conj()).real)/(
        local(left.abs().square()+right.abs().square())+1.e-9*rms(z).square())
    return z,.5*(left+right),agreement.clamp(0,1),scale/rms(y)


def evaluate(measured,keys):
    z,correction,weight,_ = measured
    result = {}
    for k in keys:
        sign,weighted = CONFIG[k]
        step = correction*weight if weighted else correction
        bounded = step/(1.+(rms(step)/(.04*rms(z))).square()).sqrt()
        result[k] = z+sign*bounded
    return result


class Recovery(nn.Module):
    def __init__(self,key,backbone,n):
        super().__init__()
        if n not in (256,8192) or key not in KEYS:
            raise ValueError("Unknown probe model")
        self.n,self.key,self.backbone = n,key,backbone
        self.register_buffer("vectors",directions(n))

    def forward(self,y):
        return evaluate(probe(self.backbone,y,self.vectors),(self.key,))[self.key]


@torch.no_grad()
def grouped(models,y):
    model = next(iter(models.values()))
    return evaluate(probe(model.backbone,y,model.vectors),models)
