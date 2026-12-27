"""Field fitting by pooling only other cycles at the same native sample phase."""
from functools import partial
import torch
from torch import nn
from torch.nn import functional as F
import cycle_field as base
import cycle_blend as cmx
from ramp_field import FIELDS, PARENT, align, match, objective, parts, rms
from panel import PEER_CYCLE_ARMS as KEYS

# Adaptive peers, then the pre-existing two-branch deployment rule.
CONFIG = dict(zip(KEYS,((False,False),(True,False),(False,True),(True,True)),strict=True))


def group_keys(g):
    if g not in (0,1):
        raise ValueError("Unknown peer model")
    return KEYS[2+g],KEYS[g]


class PeerBlock(base.CycleBlock):
    def __init__(self,dilation,adaptive):
        super().__init__(dilation)
        self.adaptive = adaptive

    def aggregate(self,h,period):
        n = h.size(-1)
        v = F.pad(h,(0,(-n)%period)).reshape(len(h),h.size(1),-1,period).permute(0,3,2,1)
        m = v.size(2)
        if m<3:
            raise ValueError("Need at least two complete periods and one peer")
        valid = torch.arange(period*m,device=h.device).view(m,period).T<n
        if self.adaptive:
            unit = F.normalize(v,dim=-1,eps=1.e-6)
            sim = (unit@unit.transpose(-1,-2))*4.
            mask = torch.eye(m,device=h.device,dtype=torch.bool) | ~valid[:,None,:]
            weights = sim.masked_fill(mask,-torch.inf).softmax(-1)
            z = weights@v
        else:
            count = valid.sum(1).to(h.dtype)-1.
            z = (v.sum(2,True)-v)/count[None,:,None,None]
        return z.permute(0,3,2,1).reshape(len(h),h.size(1),-1)[...,:n]


def render(z,delta,noise,weight):
    return cmx.blend("CMX3",z,delta,noise,weight)


def other_branch(net,y,z):
    terms = cmx.odd_probe.probe(net.backbone,y,net.vectors,anchor=z)
    noise = cmx.odd_probe.evaluate(terms,("OPR3",))["OPR3"]
    return noise,cmx.coherence(z)


class Recovery(nn.Module):
    recipes = CONFIG

    def build_field(self,n):
        return base.Field(n,partial(PeerBlock,adaptive=self.adaptive))

    def __init__(self,key,backbone,n):
        super().__init__()
        if key not in self.recipes or n not in base.PERIOD:
            raise ValueError("Unknown peer model")
        self.n,self.key,self.backbone = n,key,backbone
        self.guided = True
        self.adaptive,self.mix = self.recipes[key]
        self.field = self.build_field(n)
        self.register_buffer("vectors",cmx.directions(n))

    def recover(self,data):
        z = data[-1]
        delta = self.field(data)
        if not self.mix:
            return z+delta
        return render(z,delta,*other_branch(self,data[0],z))

    def forward(self,y):
        if y.ndim!=2 or y.size(1)!=self.n or y.dtype!=torch.complex64:
            raise ValueError("Wrong native packet")
        return self.recover(parts(self.backbone,y))


@torch.no_grad()
def grouped(models,y):
    net = next(iter(models.values()))
    if any(k!=m.key or m.adaptive!=net.adaptive for k,m in models.items()):
        raise ValueError("Do not combine different fits")
    data = parts(net.backbone,y)
    z,delta = data[-1],net.field(data)
    noise,weight = other_branch(net,y,z)
    return {k:render(z,delta,noise,weight) if m.mix else z+delta for k,m in models.items()}
