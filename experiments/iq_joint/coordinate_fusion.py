"""Compose spectral and local updates in a common receiver coordinate frame."""
import torch
from torch import nn
from candidate_benefit import Proposals,choose
from coherent_consensus import phase_tie
from iq_inverse import power,delay
from local_step import Trust,PROPOSALS,describe,combine
from pair_rank import RankHead
from panel import COORDINATE_ARMS as ARMS
from path_replay import PathEditor
from temporal_critic import CriticInverse

SPECTRAL=("PR1","PR5","PR9","PR13")
LOCAL=("LSA0","LSA4","LSA8","LSA12")


def first(key):
    if key not in ARMS:
        raise ValueError("Unknown fusion rule")
    return ARMS[ARMS.index(key)&~3]


def group(key):
    j=ARMS.index(first(key))
    return ARMS[j:j+4]


def origin(key):
    j=ARMS.index(first(key))//4
    return SPECTRAL[j] if j<len(SPECTRAL) else None


def coherence(z,u):
    a=z.reshape(len(z),-1,64)
    b=u.reshape_as(a)
    num=power((a*b.conj()).sum(2))
    denom=power(a).sum(2)*power(b).sum(2)
    return (num/denom.clamp_min(1.e-12)).clamp(0.,1.)


def orientation(y,z):
    flags=torch.zeros_like(z[:,:1].real)
    direct,unshifted=phase_tie(z,y,flags)
    shifted,compensated=phase_tie(z,delay(y,-24),1.-flags)
    a=unshifted.square()
    b=compensated.square()
    global_p=b/(a+b+1.e-7)
    left=coherence(z,direct).square()+.25*a
    right=coherence(z,shifted).square()+.25*b
    local=(right/(left+right+1.e-7)).repeat_interleave(64,dim=1)
    return global_p,local


def remove_parallel(update,reference):
    # Complex IQ with a real inner product: preserve perpendicular phase motion.
    x=update.reshape(len(update),-1,64)
    d=reference.reshape_as(x)
    dot=(x*d.conj()).real.sum(2,True)
    return (x-d*(dot/power(d).sum(2,True).clamp_min(1.e-12))).flatten(1)


def contributions(key,band,detail,whole,local):
    route=ARMS.index(key)
    if route==16:
        return torch.zeros_like(band),detail
    kind=route%4
    if kind==0:
        return band,detail
    if kind==1:
        return (1.-whole)*band,whole*detail
    if kind==2:
        return (1.-local)*band,local*detail
    return band,local*remove_parallel(detail,band)


def blend(key,z,band,detail,whole,local):
    u,v=contributions(key,band,detail,whole,local)
    return z+u+v


class Recovery(nn.Module):
    def __init__(self,key,n):
        super().__init__()
        self.key=key
        self.pr=origin(key)
        if self.pr:
            self.spectral=Proposals(n)
            self.rank=RankHead(self.pr)
        else:
            self.anchor=CriticInverse("TC1",n)
        self.edits=nn.ModuleList(PathEditor(k) for k in PROPOSALS)
        self.heads=nn.ModuleList(Trust() for _ in LOCAL)
        self.eval().requires_grad_(False)

    def source_omissions(self):
        return ["raw","full","anchor"]

    def components(self,y):
        if self.pr:
            candidates,ctx,features=self.spectral(y)
            selected=choose(candidates,self.rank.choice(ctx,features))
            z=candidates[:,0]
            band=selected-z
        else:
            z=self.anchor(y)
            band=torch.zeros_like(z)
        updates=torch.stack([m(y,z)[0]-z for m in self.edits],1)
        x,delta=describe(y,z,updates)
        weights=[]
        for i,head in enumerate(self.heads):
            scores=head(x)
            for j in (1,3):
                weights.append(head.allocate("LSA"+str(4*i+j),*scores))
        mean=torch.stack(weights).mean(0)
        detail=combine(z,delta,mean)-z
        return z,band,detail,*orientation(y,z)

    def forward(self,y,*,omit=""):
        if omit=="anchor":
            return (self.spectral.base if self.pr else self.anchor)(y)
        return blend(self.key,*self.components(y))
