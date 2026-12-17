"""Estimate each intervention's net effect on a new, packet-disjoint source bank."""
import torch
from torch import nn
from torch.nn import functional as F

from action_surface import chart,move,waveform
from band_space import spectral
from iq_inverse import power
from panel import CANDIDATE_BENEFIT_ARMS as ARMS
from risk_field import FoldLinear,FOLDS
from temporal_critic import CriticInverse
from twin_residual import ARMS as EDITORS,TwinEditor


def design(key):
    if key not in ARMS:
        raise ValueError("Unknown candidate benefit design")
    k=ARMS.index(key)
    return bool(k&4),bool(k&2),bool(k&1)


def origin(key):
    design(key)
    return ARMS[ARMS.index(key)&~1]


def utility(logits,teacher):
    # Clean pseudo-references only. Positive directions are improvements vs TC1.
    prob=teacher.softmax(1)
    conf,lab=prob.max(1,True)
    kl=F.kl_div(logits.log_softmax(-1),prob[:,None].expand_as(logits),reduction="none").sum(-1).clamp_min(0)
    gain=(kl[:,:1]-kl[:,1:])/(kl[:,:1]+kl[:,1:]+.05)
    agrees=(logits.argmax(-1)==lab).float()
    flip=agrees[:,1:]-agrees[:,:1]
    return conf[:,:,None]*torch.stack((gain.relu(),(-gain).relu(),flip.relu(),(-flip).relu()),-1)


def energy(x):
    return power(x).mean((2,4))


def describe(candidates,waves,steps,support,features):
    # Per-frequency angle and energy changes, with no teacher or simulator inputs.
    spec=spectral(waves)
    base=spec[:,3:4]
    edit=spectral(candidates[:,1:])-base
    p=energy(edit)
    signals=[p.clamp_min(1.e-10).log()/8.]
    for v in (base,spec[:,0:1]-base,spec[:,2:3]-spec[:,1:2]):
        corr=(edit*v.conj()).mean((2,4))/(p*energy(v)).clamp_min(1.e-14).sqrt()
        signals.extend((corr.real,corr.imag))
    factors=torch.stack(signals,-1)
    ctx=torch.cat((features,steps.expand(-1,16,-1),support.expand(-1,16,-1)),2)
    return ctx,factors


class Proposals(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.base=CriticInverse("TC1",n)
        self.edits=nn.ModuleList([TwinEditor(k) for k in EDITORS])
        self.eval().requires_grad_(False)

    def forward(self,y):
        a,z,frame,features=chart(self.base.prior,y)
        votes=self.base.value(features)
        steps=self.base.value.decide(votes)
        support=(votes[-1]>=0).float().mean(0)
        anchor=waveform(move(frame,steps))
        waves=torch.stack((y,a,z,anchor),1)
        candidates=torch.stack([anchor]+[net(waves,steps)[0] for net in self.edits],1)
        ctx,local=describe(candidates,waves,steps,support,features)
        return candidates,ctx,local


class Benefits(nn.Module):
    def __init__(self,key):
        super().__init__()
        self.joint,self.guard,self.hold=design(key)
        self.register_buffer("codes",torch.eye(8))
        self.context=nn.Sequential(FoldLinear(27,48),nn.SiLU(),FoldLinear(48,32),nn.SiLU())
        self.response=nn.Sequential(FoldLinear(32+7+8,48),nn.SiLU(),FoldLinear(48,32),nn.SiLU())
        self.output=nn.Sequential(FoldLinear(96 if self.joint else 32,64),nn.SiLU(),
                                  FoldLinear(64,4 if self.guard else 2))

    def forward(self,ctx,local):
        b=ctx.size(0)
        x=self.context(ctx.flatten(0,1)[None].expand(FOLDS,-1,-1))
        shared=x.view(FOLDS,b,1,16,32).expand(-1,-1,8,-1,-1)
        codes=self.codes[None,None,:,None].expand(FOLDS,b,-1,16,-1)
        joint=torch.cat((shared,local[None].expand(FOLDS,-1,-1,-1,-1),codes),-1)
        h=self.response(joint.flatten(1,3)).reshape(FOLDS,b,8,16,32)
        token=h.mean(3)
        if self.joint:
            centered=token-token.mean(2,True)
            peak=(h-h.mean(2,True)).abs().amax(3)
            token=torch.cat((token,centered,peak),-1)
        dim=4 if self.guard else 2
        return F.softplus(self.output(token.flatten(1,2)).reshape(FOLDS,b,8,dim)-3.)

    def scores(self,out):
        gain=out[...,0]-out[...,1]
        if self.guard:
            gain=.5*gain+.5*(out[...,2]-2.*out[...,3])
        return gain.mean(0)

    def choice(self,ctx,local):
        gain=self.scores(self(ctx,local))
        pick=torch.cat((torch.zeros_like(gain[:,:1]),gain),1).argmax(1)
        if self.hold:
            pick=torch.where(ctx[:,0,-1]>0,pick,torch.zeros_like(pick))
        return pick


def choose(candidates,idx):
    return candidates.gather(1,idx[:,None,None].expand(-1,1,candidates.size(-1))).squeeze(1)


def loss(out,labels,rx):
    error=(out-labels[None,:,:,:out.size(-1)]).square().mean((2,3))
    keep=rx[None]!=torch.arange(FOLDS,device=rx.device)[:,None]
    return ((keep*error).sum(1)/keep.sum(1).clamp_min(1)).mean()


class Recovery(nn.Module):
    def __init__(self,key,n):
        super().__init__()
        self.pool=Proposals(n)
        self.head=Benefits(key)

    def source_omissions(self):
        return ["raw","full","anchor"]

    def forward(self,y,*,omit=""):
        pool,ctx,local=self.pool(y)
        if omit=="anchor":
            return pool[:,0]
        return choose(pool,self.head.choice(ctx,local))
