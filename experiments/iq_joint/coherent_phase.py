"""Estimate the output phase of each rotated view using only this packet."""
import torch
from torch import nn
from torch.nn import functional as F
from panel import COHERENT_PHASE_ARMS as KEYS
from phase_projection import phases

PARENT = "BTL1"
CONFIG = dict(zip(KEYS,((False,False),(True,False),(False,True),(True,True)),strict=True))
TOL = .03


def group_keys(i):
    if i!=0:
        raise ValueError("One shared four-phase evaluation")
    return KEYS


def phase_register(terms):
    # A global unit phasor leaves each view's amplitude and relative phase intact.
    z,alternatives = terms[:,:1],terms[:,1:]
    cross = (z*alternatives.conj()).mean(2,True)
    phase = torch.where(cross.abs()>0,cross/cross.abs().clamp_min(1.e-30),torch.ones_like(cross))
    return z,alternatives*phase-z


def reliability(z,delta):
    power = z.abs().square()
    norm = power.mean(2,True).clamp_min(1.e-12)
    error = delta.abs().square()
    global_ratio = error.mean(2,True)/norm
    # A 33-sample moving average avoids hard boundaries in the rendered IQ.
    def pool(x):
        return F.avg_pool1d(x,33,1,16,count_include_pad=False)
    local_ratio = pool(error)/(pool(power)+.05*norm)
    return 1./(1.+global_ratio/TOL**2),1./(1.+local_ratio/TOL**2)


def render(z,delta,global_w,local_w,recipe):
    use_global,use_local = recipe
    if not (use_global or use_local):
        return z[:,0]+.25*delta.sum(1)
    w = (global_w if use_global else 1.)*(local_w if use_local else 1.)
    return z[:,0]+(w*delta).sum(1)/(1.+w.sum(1))


def evaluate(terms,keys):
    z,delta = phase_register(terms)
    gw,lw = reliability(z,delta)
    return {k:render(z,delta,gw,lw,CONFIG[k]) for k in keys}


class Recovery(nn.Module):
    def __init__(self,key,backbone,n):
        super().__init__()
        if key not in CONFIG:
            raise ValueError("Invalid projection")
        self.key,self.backbone,self.n = key,backbone,n

    def forward(self,y):
        if y.ndim!=2 or y.size(1)!=self.n:
            raise ValueError("Wrong packet length")
        return evaluate(phases(self.backbone,y,4),(self.key,))[self.key]


@torch.no_grad()
def grouped(models,y):
    if any(m.key!=k for k,m in models.items()):
        raise ValueError("Different output keys")
    terms = phases(next(iter(models.values())).backbone,y,4)
    return evaluate(terms,models)
