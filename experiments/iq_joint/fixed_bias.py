"""Calibrate the sign of the displacement under a second application of BTL1."""
import torch
from torch import nn
from band_repair import rms, align
from odd_probe import tangent, PARENT
from iq_inverse import delay
from panel import FIXED_BIAS_ARMS as KEYS

CONFIG = dict(zip(KEYS,(("reverse",),("forward",),("wave",),("identity",)),strict=True))
CELLS = 48


def group_keys(g):
    if g!=0:
        raise ValueError("One common source model")
    return KEYS


def describe(y,z,second):
    unit = z/rms(z)
    drift = tangent(unit,second/rms(second)-unit,True)
    size = rms(drift)
    limited = drift/(1.+(size/.02).square()).sqrt()
    # Choose between original alignment and the alternate 24-sample origin.
    # The missing part of the latter is excluded from the gap and correlation.
    def frame(x,m):
        a,b = x/rms(x),unit*m/rms(unit*m)
        corr = (a*b.conj()).mean(1,True)
        gap = 1.-corr.abs().square().clamp(0.,1.)
        residual = align(a,b)-b
        v = drift*m
        cosine = (residual*v.conj()).real.mean(1,True)/(rms(residual)*rms(v))
        return gap,cosine
    gap0,c0 = frame(y,torch.ones_like(y.real))
    gap1,c1 = frame(delay(y,-24),delay(torch.ones_like(y.real),-24))
    gap,cosine = torch.minimum(gap0,gap1),torch.where(gap0<=gap1,c0,c1)
    def bins(x,edges):
        return (x>x.new_tensor(edges)).sum(1)
    cell = (bins(gap,[.01,.06,.2])*4+bins(size,[.008,.016,.032]))*3+bins(cosine,[-.1,.1])
    return z,rms(z)*limited,cell


def action(key,stats):
    if key==KEYS[0]:
        return torch.full_like(stats[:,0,0],-1.)
    if key==KEYS[1]:
        return torch.ones_like(stats[:,0,0])
    if key==KEYS[2]:
        score = stats[:,:,3]
    elif key==KEYS[3]:
        score = stats[:,:,0]-1.5*stats[:,:,1]-stats[:,:,2]
    else:
        raise ValueError("Invalid fixed-point action")
    best,index = score.max(1)
    return torch.where(best>0,2.*index-1.,0.)


def render(key,table,inputs):
    z,step,cell = inputs
    return z+step*action(key,table[cell])[:,None]


class Recovery(nn.Module):
    def __init__(self,key,backbone,n):
        super().__init__()
        if key not in KEYS or n not in (256,8192):
            raise ValueError("Unexpected recovery rule")
        self.key,self.backbone,self.n = key,backbone,n
        self.register_buffer("table",torch.zeros(CELLS,2,4))

    def components(self,y):
        if y.ndim!=2 or y.size(1)!=self.n or y.dtype!=torch.complex64:
            raise ValueError("Require a native complex packet")
        z = self.backbone(y)
        return describe(y,z,self.backbone(z))

    def forward(self,y):
        return render(self.key,self.table,self.components(y))


@torch.no_grad()
def grouped(models,y):
    parts = next(iter(models.values())).components(y)
    return {k:render(k,m.table,parts) for k,m in models.items()}
