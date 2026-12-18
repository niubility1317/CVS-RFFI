"""Distill a packet-local ordering of concrete corrections with or without IQ context."""
import torch
from torch.nn import functional as F
from torch import nn
import relative_action as original
from relative_action import FOLDS,N,REFS,av,base
from panel import FEATURE_RANK_ARMS as ARMS

CONTEXT=2048
RULES=("effect","feature","both","other")


def first(key):
    if key not in ARMS:
        raise ValueError("Unknown feature comparison")
    return ARMS[ARMS.index(key)&~7]


def group(key):
    i=ARMS.index(first(key))
    return ARMS[i:i+8]


def config(key):
    first(key)
    i=ARMS.index(key)
    return dict(guide="sequence" if i&8 else "joint",hard=False,signal=bool(i&16),
                reference=REFS[(i//4)%2],rule=RULES[i%4])


def waveform(dsp,y,z):
    def pair(q):
        a=dsp(q)
        return torch.cat((a[:,0].flatten(1),(a.mean(1)-a[:,0]).flatten(1)),1)
    return torch.cat((pair(y/base.rms(y)),pair(z)),1)


class Comparator(original.Comparator):
    def __init__(self,signal):
        super().__init__()
        self.signal=signal
        self.cond=nn.Sequential(av.FoldLinear(CONTEXT,64),nn.SiLU(),av.FoldLinear(64,192))

    def forward(self,x,indices,iq):
        b=len(x)
        h=self.block(x.flatten(0,1)[None].expand(FOLDS,-1,-1)).view(FOLDS,b,N,96)
        if self.training or self.signal:
            gain,offset=self.cond(iq[None].expand(FOLDS,-1,-1)).chunk(2,dim=2)
            h=h+float(self.signal)*(h*gain.tanh()[:,:,None]+offset[:,:,None])
        return self.compare(h,indices)


def supervision(target,indices,guide):
    # Cached teacher channels are [agreement,margin,joint,sequence,time,PA,...].
    if guide not in ("joint","sequence"):
        raise ValueError("Unmeasured teacher branch")
    col=2 if guide=="joint" else 3
    value=target[:,:,col]
    delta=value[:,None]-value.gather(1,indices)[:,:,None]
    return delta/delta.abs().amax(2,True).clamp_min(.001)


def objective(raw,target,indices,rx,importance,guide):
    loss,stats=original.fit_loss(raw,target,indices,rx,importance,False)
    desired=supervision(target,indices,guide)
    pred=raw[...,4].tanh()
    active=torch.arange(N,device=raw.device)[None,None,:]!=indices[:,:,None]
    pred=pred*active
    fit=(pred-desired[None]).square().mean((2,3))
    # Match a distribution over all proposals, not just the largest teacher score.
    teacher=(4.*desired).softmax(2)
    rank=F.kl_div((4.*pred).log_softmax(3),teacher[None].expand_as(pred),reduction="none").sum(3).mean(2)
    mask=(torch.arange(FOLDS,device=rx.device)[:,None]!=rx[None]).float()
    cost=((fit+.25*rank)*mask*importance[None]).sum(1)/mask.sum(1).clamp_min(1)
    return loss+.5*cost.sum(),torch.cat((stats[:2],cost.mean().view(1).detach()))


def scores(raw):
    return torch.cat((original.utility(raw),raw[...,4].tanh()),-1)


def select(values,anchors,side,rule):
    gain,order=values.split(N,dim=-1)
    if rule=="effect":
        return original.select(gain,anchors,side,"all")
    if rule=="feature":
        return original.select(order,anchors,side,"all")
    if rule not in ("both","other"):
        raise ValueError("Unknown joint decision")
    # Both fold-adjusted effects must be positive for the very same candidate.
    lower=order.mean(0)-order.std(0,unbiased=False)
    supported=gain.masked_fill((lower<=0)[None],0.)
    return original.select(supported,anchors,side,"other" if rule=="other" else "all")


def choose(key,z,moves,values):
    cfg=config(key)
    idx=select(values[...,:-1],values[0,...,-1].long(),REFS.index(cfg["reference"]),cfg["rule"])
    w=F.one_hot(idx,N)[:,1:].to(values)
    return z+(w[:,:,None]*moves).sum(1),w


class Recovery(original.Recovery):
    def __init__(self,key,n):
        super().__init__(key,n)
        self.head=Comparator(config(key)["signal"])

    @torch.no_grad()
    def proposals(self,y):
        z,moves,x,ref=self.measure(y)
        iq=waveform(self.library.original.dsp,y,z) if self.head.signal else None
        values=scores(self.head(x,ref,iq))
        return z,moves,torch.cat((values,ref[None,:,:,None].expand(FOLDS,-1,-1,-1).to(values)),-1)

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]
