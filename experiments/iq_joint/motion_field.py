"""Packet-only elastic time correction. No reference, reader or receiver ID at inference."""
import torch
from torch import nn
from torch.nn import functional as F
from iq_inverse import power
from panel import MOTION_ARMS as ARMS
from risk_field import FoldLinear,FOLDS
from temporal_critic import CriticInverse

CUTS=(0,-24,-8,8,24)
CELLS=16


def first(key):
    if key not in ARMS:
        raise ValueError("Unknown motion policy")
    return ARMS[ARMS.index(key)&~1]


def group(key):
    i=ARMS.index(first(key))
    return ARMS[i:i+2]


def fields(n):
    t=torch.linspace(-1.,1.,n)
    constant=torch.ones_like(t)
    profiles=[.125*constant,.5*constant,1.5*constant,.5*t,1.5*t,.75*(1.-2.*t.square())]
    return torch.stack([q*sign for q in profiles for sign in (-1.,1.)])


def resample(z,advance):
    # Cubic interpolation on genuine neighboring observations. Keep the two edge
    # samples on either side unchanged whenever the stencil would leave the packet.
    n=z.size(1)
    pos=advance+torch.arange(n,device=z.device)
    k=pos.floor().long()
    good=(k>=1)&(k<n-2)
    t=pos-k
    k=k.clamp(1,n-3)
    u=z[:,None].expand(-1,len(advance),-1)
    a,b,c,d=(u.gather(2,(k+j)[None].expand(len(z),-1,-1)) for j in (-1,0,1,2))
    result=b+.5*t*((c-a)+t*((2*a-5*b+4*c-d)+t*(3*(b-c)+d-a)))
    return torch.where(good,result,u)


def describe(y,z,cut=0):
    # All cuts have the same aperture. They contain no padding, wrapped samples
    # or data from another packet, even at the most extreme controlled offset.
    if cut not in CUTS:
        raise ValueError("Cut outside measured support")
    u=torch.stack((y,z),1)[:,:,32+cut:y.size(1)-32+cut]
    scale=power(u).mean(2,True).clamp_min(1.e-7).sqrt()
    u=(u/scale).reshape(len(y),2,CELLS,-1)
    result=[power(u).reshape(len(y),2,CELLS,4,-1).mean(-1).log1p()]
    for lag in (1,3,6):
        # Each cell is at least 12 samples long. The groups never straddle a cut.
        a,b=u[...,lag:],u[...,:-lag]
        v=(a*b.conj()).reshape(len(y),2,CELLS,2,-1).mean(-1) if lag==6 else (a*b.conj()).mean(-1,True)
        result.append(torch.view_as_real(v).flatten(3))
    h=torch.cat(result,-1).transpose(1,2).flatten(2)
    t=torch.linspace(-1.,1.,CELLS,device=y.device)
    return torch.cat((h,torch.stack((t,t.square()),1)[None].expand(len(y),-1,-1)),2)


class Motion(nn.Module):
    def __init__(self,dim=26):
        super().__init__()
        self.encoder=nn.Sequential(FoldLinear(dim,64),nn.SiLU(),FoldLinear(64,32),nn.SiLU())
        self.shape=nn.Sequential(FoldLinear(32*CELLS,96),nn.SiLU(),FoldLinear(96,64),nn.SiLU())
        self.local=FoldLinear(32,2)
        self.decision=FoldLinear(64,12+len(CUTS))

    def forward(self,x):
        h=self.encoder(x.flatten(0,1)[None].expand(FOLDS,-1,-1))
        summary=self.shape(h.reshape(FOLDS,len(x),-1))
        scores,cut=self.decision(summary).split((12,len(CUTS)),-1)
        return scores,cut,self.local(h).reshape(FOLDS,len(x),CELLS,2)


def loss_function(key,net,x,gains,truth,rx,j):
    objective=ARMS.index(first(key))//2
    scores,_,local=net(x[:,0])
    wave,identity=gains.unbind(-1)
    target=wave if objective==0 else (.2*wave+.8*identity)
    cost=(scores-target[None]).square().mean(2)
    if objective>=2:
        cost=cost+.02*(local.sigmoid()-truth[None]).square().mean((2,3))
    else:
        cost=cost+0.*local.sum((2,3))
    if objective==3:
        _,cut,_=net(x[torch.arange(len(x),device=x.device),j])
        ce=F.cross_entropy(cut.flatten(0,1),j.repeat(FOLDS),reduction="none")
        cost=cost+.005*ce.view(FOLDS,-1)
    mask=(torch.arange(FOLDS,device=rx.device)[:,None]!=rx[None]).float()
    return ((cost*mask).sum(1)/mask.sum(1).clamp_min(1)).sum()


def weights(key,scores):
    i=ARMS.index(key)
    gain=scores.mean(0)-.5*scores.std(0,unbiased=False)
    if i%2==0:
        gain=F.pad(gain[:,:6],(0,6))
    good=gain.relu().square()
    return good/(good.sum(1,True)+.0004)


def combine(base,proposals,w):
    return base+((proposals-base[:,None])*w[:,:,None]).sum(1)


class Recovery(nn.Module):
    def __init__(self,key,n):
        super().__init__()
        first(key)
        self.key=key
        self.base=CriticInverse("TC1",n)
        self.head=Motion()
        self.register_buffer("profile",fields(n))

    def inputs(self,y,z):
        return describe(y,z)

    def allocate(self,key,scores):
        return weights(key,scores)

    def source_omissions(self):
        return ["raw","full","anchor"]

    def forward(self,y,*,omit=""):
        z=self.base(y)
        if omit=="anchor":
            return z
        scores=self.head(self.inputs(y,z))[0]
        return combine(z,resample(z,self.profile),self.allocate(self.key,scores))
