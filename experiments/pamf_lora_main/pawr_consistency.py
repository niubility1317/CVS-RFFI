"""Delay and phase consistency features for symmetric PAWR candidate selection."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_local_selector as previous


local, study, branch = previous.local, previous.study, previous.branch
MODES = ("factorized", "consistent", "ranked")
ACTION_NAMES = tuple(local.LABELS[i] for i in previous.COLUMNS)
FOCUSED_ACTIONS = (*local.ENDPOINTS, "aligned_action")


def phase_summary(e):
    """Short-window relative phase, separated from the unknown global phase."""
    a=e.unflatten(-1,(-1,128))
    b=a.flip(1)
    cross=(b*a.conj()).mean(-1)
    coh=(cross.abs()/(local.power(a)*local.power(b)).clamp_min(1e-12).sqrt()).clamp(0,1)
    ph=torch.polar(torch.ones_like(coh),torch.angle(cross))
    weighted=coh*ph
    m=weighted.mean(-1)
    mean=coh.mean(-1)
    concentration=(m.abs()/mean.clamp_min(1e-7)).clamp(0,1)
    pair=coh[...,1:]*coh[...,:-1]
    temporal=(pair*(ph[...,1:]*ph[...,:-1].conj()).real).sum(-1)/pair.sum(-1).clamp_min(1e-7)
    centered=ph*torch.polar(torch.ones_like(mean),-torch.angle(m))[...,None]
    signal=(coh*centered.imag.square()).sum(-1)/coh.sum(-1).clamp_min(1e-7)
    drift=(coh*(1-centered.real)).sum(-1)/coh.sum(-1).clamp_min(1e-7)
    half=weighted.unflatten(-1,(4,-1)).mean(-1)
    half_phase=torch.angle(half)
    half_delta=torch.cos(half_phase[...,1:]-half_phase[...,:-1]).mean(-1)
    return torch.stack((mean,concentration,temporal,signal,drift,half_delta,m.real,m.imag),-1)


def delay_summary(e):
    """Check support for the same shift in the two interleaved window grids."""
    _,_,coh,lag=local.local_alignment(e,32,2)
    _,_,zero,_=local.local_alignment(e,32,0)
    lag,coh,zero=lag[...,1:-1],coh[...,1:-1],zero[...,1:-1]
    weight=(coh-.15).clamp_min(0)
    w=weight.sum(-1).clamp_min(1e-6)
    phase=torch.arange(-2,3,device=e.device)
    support=(weight[...,None]*(lag[...,None]==phase)).sum(-2)/w[...,None]
    # Nonoverlapping windows within each grid. Check that the preferred lag also transfers.
    left,right=weight[...,::2],weight[...,1::2]
    v1=(left[...,None]*(lag[...,::2,None]==phase)).sum(-2)/left.sum(-1,keepdim=True).clamp_min(1e-6)
    v2=(right[...,None]*(lag[...,1::2,None]==phase)).sum(-2)/right.sum(-1,keepdim=True).clamp_min(1e-6)
    cross=(v1*v2).sum(-1)
    adjacent=(lag[...,1:]==lag[...,:-1]).float().mean(-1)
    change=(coh-zero).clamp_min(0).mean(-1)
    active=(weight*(lag!=0)).sum(-1)/w
    signed=(weight*lag).sum(-1)/(2*w)
    absolute=(weight*lag.abs()).sum(-1)/(2*w)
    return torch.stack((cross,adjacent,change,active,signed,absolute,coh.mean(-1),support.amax(-1)),-1)


def observe(y,paths,parent):
    endpoints,middle=paths(y)
    c,_=local.local_candidates(y,endpoints)
    c=c[:,previous.COLUMNS]
    anchor=study.parent_index(y,endpoints,middle,parent)
    e=local.evidence(y,c)
    ref=e[torch.arange(len(y),device=y.device),anchor][:,None]
    previous_features=torch.cat((ref.expand_as(e),e-ref),2)
    scaled=y.shape[-1]==256
    physics=delay_summary(endpoints) if scaled else phase_summary(endpoints)
    sides=torch.arange(c.shape[1],device=y.device)%2
    direct=physics[:,sides]
    p_ref=physics[torch.arange(len(y),device=y.device),anchor][:,None]
    shape=previous_features
    iq=torch.cat((shape.mean(-1),shape.std(-1,correction=0),shape.amax(-1),shape.amin(-1)),2)
    return c,previous_features,iq,torch.cat((p_ref.expand_as(direct),direct-p_ref),2),physics,anchor


def diagnostic(y,c,physics,idx):
    """Compare one shared counterfactual per packet, irrespective of the ranker."""
    arange=torch.arange(len(y),device=y.device)
    w=y.shape[-1]==256
    # WiSig uses the short-integer joint column. LoRa uses the zero-lag phase column.
    a=idx+(12 if w else 4)
    p=physics[arange,idx]
    magnitude=(local.power(c[arange,a]-c[arange,idx])/
               local.power(y).clamp_min(1e-8)).sqrt()
    if w:
        score = p[:,0]*p[:,2]*(.25+.75*p[:,3])
        component = p[:,0]
    else:
        score = p[:,0]*(.5*p[:,1]+.3*p[:,2]+.2*p[:,5])*(.02+p[:,4]).sqrt()
        component = p[:,1]
    return a,torch.stack((score,component,magnitude),1)


def observe_focused(y,paths,parent):
    endpoints,middle=paths(y)
    anchor=study.parent_index(y,endpoints,middle,parent)
    index=torch.arange(len(y),device=y.device)
    w=y.shape[-1]==256
    g,t,_,_=local.local_alignment(endpoints,32 if w else 128,2 if w else 0)
    _,phase,joint=local.capped_scale(endpoints,y,g,t)
    revision=(joint if w else phase)[index,anchor][:,None]
    candidates=torch.cat((endpoints,revision),1)
    evidence=local.evidence(y,candidates)
    ref=evidence[index,anchor][:,None]
    features=torch.cat((ref.expand_as(evidence),evidence-ref),2)
    iq=torch.cat((features.mean(-1),features.std(-1,correction=0),features.amax(-1),features.amin(-1)),2)
    physics=delay_summary(endpoints) if w else phase_summary(endpoints)
    own=physics[index,anchor][:,None]
    other=physics[index,1-anchor][:,None]
    directional=torch.cat((physics,other),1)
    return candidates,features,iq,torch.cat((own.expand_as(directional),directional-own),2),physics,anchor


class Reader(nn.Module):
    def __init__(self,with_physics):
        super().__init__()
        self.with_physics=with_physics
        self.net=nn.Sequential(nn.LayerNorm(112),nn.Linear(112,64),nn.SiLU(),
                               nn.Linear(64,32),nn.SiLU(),nn.Linear(32,2))

    def forward(self,iq,physical):
        return self.net(torch.cat((iq,physical if self.with_physics else torch.zeros_like(physical)),2))


def expected(logits):
    flip=logits[...,0].sigmoid()
    p=(logits[...,1]-math.log(4.)).sigmoid()
    return flip*(p-1.25*(1-p))


def merit(logits,anchor,focused=False):
    s=expected(logits)
    if focused:
        return torch.cat((torch.full_like(s[:,:2],-2.),s[:,2:]),1)
    return s.scatter(1,anchor[:,None],-2.)


def loss(logits, utility, confidence, rank=False):
    changed=utility!=0
    gain=utility>0
    w=confidence[:,None]
    event=F.binary_cross_entropy_with_logits(logits[...,0],changed.float(),reduction="none")
    sign=F.binary_cross_entropy_with_logits(logits[...,1],gain.float(),pos_weight=logits.new_tensor(4.),
                                           reduction="none")
    conditional=(sign*w*changed).sum()/((w*changed).sum().clamp_min(1.))
    fit=(event*w).sum()/(confidence.sum()*utility.shape[1])+conditional
    if rank:
        v=expected(logits)
        # Pair positive and negative outcomes from the same packets first, then
        # add a cross-packet separation term to target practical top-k coverage.
        positives=(utility>0)
        negatives=(utility<0)
        p=v.masked_fill(~positives,2.).amin(1)
        n=v.masked_fill(~negatives,-2.).amax(1)
        both=positives.any(1)&negatives.any(1)
        pair=F.softplus((n-p)/.10)
        adverse=v[negatives]
        beneficial=v[positives]
        if beneficial.numel() and adverse.numel():
            n_avg=torch.quantile(adverse,.80)
            rank_cost=F.softplus((n_avg-beneficial)/.10).mean()
            fit=fit+.20*rank_cost
        fit=fit+.30*(pair*both*w[:,0]).sum()/(both*w[:,0]).sum().clamp_min(1.)
    return fit


def choose(best,c,anchor,threshold):
    return previous.choose(best,c,anchor,threshold)


class Recovery(nn.Module):
    """All paths execute; the sample chooses its own reference and correction."""
    def __init__(self,paths,parent,head,cutoff,focused=False):
        super().__init__()
        self.paths,self.parent,self.head=paths,parent,head
        self.cutoff=cutoff
        self.focused=focused

    def forward(self,y):
        run=observe_focused if self.focused else observe
        c,_,x,p,_,i=run(y,self.paths,self.parent)
        action=choose(merit(self.head(x,p),i,self.focused),c,i,self.cutoff)
        return branch.selected_iq(c,action)
