"""Rank candidate waveforms, then estimate the benefit of accepting the winner."""

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_audit as audit


base, prior = audit.model, audit.prior
RANKERS = ("legacy","ordinal","harm_aware")
CHANNELS = ("raw","learned")
RATES = (.01,.05)
RULES = tuple(f"{r}_{g}" for r in RANKERS for g in CHANNELS)
VARIANTS = tuple(f"{rule}_{rate:.2f}" for rule in RULES for rate in RATES)


class Adoption(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.LayerNorm(118),nn.Linear(118,48),nn.SiLU(),nn.Linear(48,3))

    def forward(self,features):
        return self.net(features)


def init_ranker(legacy):
    ranker=copy.deepcopy(legacy).requires_grad_(True)
    ranker.net[-1].reset_parameters()
    ranker.train()
    return ranker


def targets(clean,logits,anchor):
    ps=clean.argmax(-1)
    hit=logits.argmax(2)==ps[:,None]
    rd=hit.gather(1,anchor[:,None])
    harm=rd&~hit
    k=ps[:,None,None].expand(*logits.shape[:2],1)
    target=logits.gather(-1,k).squeeze(-1)
    foil=logits.scatter(-1,k,-torch.inf).amax(-1)
    margin=((target-foil)/2.).tanh()
    a=clean.topk(2).values
    gap=a[:,0]-a[:,1]
    return hit, harm, margin, .2+.8*gap/(gap+2.)


def rank_loss(z,hit,harm,margin,conf,guarded):
    q,h=z.unbind(-1)
    pred=F.binary_cross_entropy_with_logits(q,hit.float(),reduction="none")
    bad=F.binary_cross_entropy_with_logits(h,harm.float(),reduction="none")
    soft=F.smooth_l1_loss(q.tanh(),margin,reduction="none")
    weights=(1.+1.5*harm.float()) if guarded else torch.ones_like(q)
    risk=(pred*weights+.45*bad+.30*soft).mean(1)
    # All correct and wrong candidates in this packet provide pairwise supervision.
    rank=q-(1.25*h.sigmoid() if guarded else 0.)
    gap=(rank[:,:,None]-rank[:,None,:])
    pair=hit[:,:,None]&~hit[:,None,:]
    poor=1.+2.*harm[:,None,:].float() if guarded else torch.ones_like(gap)
    hinge=(F.softplus(.25-gap)*pair*poor).sum((1,2))/pair.sum((1,2)).clamp_min(1)
    return ((risk+.45*hinge)*conf).sum()/conf.sum()


def rank(legacy,ordinal,harm_aware,x,p,ref):
    old=base.merit(legacy(x,p),ref)
    z=ordinal(x,p)
    a=z[...,0].scatter(1,ref[:,None],-100.)
    f=harm_aware(x,p)
    b=(f[...,0]-1.25*f[...,1].sigmoid()).scatter(1,ref[:,None],-100.)
    return old,a,b


def feature(score,x,p,ix,ref):
    j=torch.arange(len(x),device=x.device)
    allowed=torch.arange(x.shape[1],device=x.device)[None,:]!=ref[:,None]
    chosen=x[j,ix]
    phys=p[j,ix]
    top, runner=score.topk(2,1).values.unbind(-1)
    batch_mean=(score*allowed).sum(1)/allowed.sum(1)
    disagreement=((score-batch_mean[:,None]).square()*allowed).sum(1)/allowed.sum(1)
    strength=chosen[:,12:24].abs().mean(1)
    choice_ref=phys[:,8:].abs().mean(1)
    rank_signal=torch.stack((top,top-runner,top-batch_mean,disagreement.sqrt(),strength,choice_ref),1)
    return torch.cat((chosen,phys,rank_signal),1)


def gate_loss(logits,target,w):
    # Weight both useful and harmful rare outcomes, then restore their priors at readout.
    value=F.cross_entropy(logits,target+1,weight=logits.new_tensor((2.,1.,4.)),reduction="none")
    return (value*w).sum()/w.sum()


def gate_value(logits):
    p=(logits-logits.new_tensor((math.log(2.),0.,math.log(4.)))).softmax(-1)
    return p[:,2]-1.5*p[:,0]


def choices(ranks,gates,c,x,p,ref):
    values=[]
    picks=[]
    for v,gate in zip(ranks,gates,strict=True):
        k=prior.prev.route.minimum(-v,c)
        values.extend((v.gather(1,k[:,None]).squeeze(1),gate_value(gate(feature(v,x,p,k,ref)))))
        picks.append(k)
    return torch.stack(values,1),torch.stack(picks,1)


def thresholds(values,clean):
    disturbed=values[clean:]
    if not len(disturbed) or not bool(disturbed.isfinite().all()):
        raise ValueError("Source calibration scores must be finite and include disturbed IQ")
    sorted=disturbed.sort(0,descending=True).values
    limits=[]
    for rate in RATES:
        n=max(1,int(len(disturbed)*rate))
        best=sorted[n-1]
        limits.append(torch.nextafter(best,best.new_full(best.shape,-torch.inf)))
    return torch.stack(limits,1)


class Recovery(nn.Module):
    def __init__(self,paths,parent,rankers,gates,cutoffs,rule,rate):
        super().__init__()
        self.paths,self.parent=paths,parent
        self.rankers,self.gates=nn.ModuleList(rankers),nn.ModuleList(gates)
        self.rule=RULES.index(rule)
        self.rate=RATES.index(rate)
        self.register_buffer("threshold",torch.as_tensor(cutoffs,dtype=torch.float32))

    def forward(self,y):
        c,_,x,p,_,ref=base.observe(y,self.paths,self.parent)
        v,j=choices(rank(*self.rankers,x,p,ref),self.gates,c,x,p,ref)
        k=torch.where(v[:,self.rule]>self.threshold[self.rule,self.rate],j[:,self.rule//2],ref)
        return base.branch.selected_iq(c,k)
