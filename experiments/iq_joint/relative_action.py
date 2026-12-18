"""Predict the outcome of changing the decision of a frozen single-packet restorer."""
import math
import torch
from torch import nn
from torch.nn import functional as F
import step_choice as base
from step_choice import av,risk
from panel import RELATIVE_ACTION_ARMS as ARMS

FOLDS=av.FOLDS
N=61
FEATURES=base.FEATURES+64+4+1
REFS=("AVP14","SRK1")
RULES=("all","new","other","strict")
# No change, newly restored agreement, lost agreement, margin and nine teacher effects.
OUTPUTS=13


def first(key):
    if key not in ARMS:
        raise ValueError("Unknown relative action row")
    return ARMS[ARMS.index(key)&~7]


def group(key):
    i=ARMS.index(first(key))
    return ARMS[i:i+8]


def config(key):
    first(key)
    i=ARMS.index(key)
    return dict(guide=bool(i&8),hard=bool(i&16),reference=REFS[(i//4)%2],rule=RULES[i%4])


def references(a,s):
    # Indices 1..20 refer to the exact DGR actions; zero is the original SFD11.
    left=av.weights(a,"lower")
    right=risk.decision(s,True)
    w=torch.stack((left,right),1)
    return torch.where(w.sum(2)>0,w.argmax(2)+1,0)


def features(z,moves,x,a,s):
    # Each representation is local to the packet, including the relative phase.
    d=moves/moves.abs().square().mean(2,True).sqrt().clamp_min(1.e-12)
    prior=z/base.rms(z)
    signal=torch.fft.fft(prior,norm="ortho")
    diff=torch.fft.fft(d,norm="ortho")
    cross=(signal[:,None].conj()*diff).reshape(len(z),60,16,-1).mean(3)
    lag=(d.conj()*d.roll(1,2)).reshape(len(z),60,16,-1).mean(3)
    code=torch.view_as_real(torch.cat((cross,lag),2)).flatten(2)
    scores=torch.stack((a.mean(0),a.std(0,unbiased=False),
                        s.mean(0),s.std(0,unbiased=False)),2)
    rows=torch.cat((x,code,F.pad(scores,(0,0,0,40)),torch.zeros_like(x[:,:,:1])),2)
    full=F.pad(rows,(0,0,1,0))
    full[:,0,-1]=1.
    return full


class Comparator(nn.Module):
    def __init__(self):
        super().__init__()
        self.block=nn.Sequential(av.FoldLinear(FEATURES,96),nn.SiLU(),
                                 av.FoldLinear(96,96),nn.SiLU())
        self.read=nn.Sequential(av.FoldLinear(384,96),nn.SiLU(),av.FoldLinear(96,OUTPUTS))

    def forward(self,x,indices):
        b=len(x)
        h=self.block(x.flatten(0,1)[None].expand(FOLDS,-1,-1)).view(FOLDS,b,N,96)
        return self.compare(h,indices)

    def compare(self,h,indices):
        b=len(h[0])
        ref=h.gather(2,indices[None,:,:,None].expand(FOLDS,b,2,96))
        delta=h[:,:,None]-ref[:,:,:,None]
        ctx=h.mean(2,True).unsqueeze(2).expand_as(delta)
        v=torch.cat((delta,delta.abs(),ref[:,:,:,None].expand_as(delta),ctx),4)
        return self.read(v.flatten(1,3)).view(FOLDS,b,2,N,OUTPUTS)


def relative(target,indices):
    own=target.gather(1,indices[:,:,None].expand(-1,-1,target.shape[-1]))
    return target[:,None]-own[:,:,None]


def utility(raw):
    adjusted=raw[...,:3]-raw.new_tensor([0.,math.log(av.BOOST),math.log(av.BOOST)])
    p=adjusted.softmax(-1)
    return p[...,1]-p[...,2]


def fit_loss(raw,target,indices,rx,importance,guide):
    delta=relative(target,indices)
    gain=delta[...,0]
    event=(gain>0).long()+2*(gain<0).long()
    # Never evaluate a training loss for the comparison of a candidate with itself.
    valid=torch.arange(N,device=rx.device)[None,None,:]!=indices[:,:,None]
    ce=-raw[...,:3].log_softmax(-1).gather(-1,event[None,:,:,:,None].expand(FOLDS,-1,-1,-1,-1)).squeeze(-1)
    ce=ce*torch.where(event==0,1.,av.BOOST)
    gap=raw[...,3].tanh()-delta[None,...,1].tanh()
    extra=ce.new_zeros(ce.shape)
    if guide:
        # Seven frozen branches, the time relation matrix and the exact noise-free response.
        expected=(delta[...,2:]*32.).tanh()
        extra=(raw[...,4:].tanh()-expected[None]).square().mean(-1)
    mask=(torch.arange(FOLDS,device=rx.device)[:,None]!=rx[None]).float()
    def reduce(x,weight):
        per=(x*valid[None]).sum((2,3))/(2*(N-1))
        return (per*mask*weight[None]).sum(1)/mask.sum(1).clamp_min(1)
    main=reduce(ce+gap.square(),importance)
    branch=reduce(extra,importance.sqrt())
    a,b=slice(0,24),slice(24,48)
    p=raw[...,:3].softmax(-1)
    error=p[...,1]-p[...,2]-gain[None]
    twin=(gap[:,a]-gap[:,b]).square()+(error[:,a]-error[:,b]).square()
    use=(valid[a]&valid[b])[None]
    per=(twin*use).sum((2,3))/use.sum((2,3)).clamp_min(1)
    shared=mask[:,a]*mask[:,b]
    contrast=(per*shared*importance[None,a].sqrt()).sum(1)/shared.sum(1).clamp_min(1)
    total=main+.5*contrast+.5*branch
    return total.sum(),torch.stack((main.mean(),contrast.mean(),branch.mean())).detach()


def select(values,anchors,side,rule):
    # Compare each actual action against the current reference, not against the raw prior.
    v=values[:,:,side]
    anchor=anchors[:,side]
    ids=torch.arange(N,device=v.device)[None]
    allowed=ids!=anchor[:,None]
    if rule=="new":
        allowed=allowed&(ids>20)
    elif rule=="other":
        allowed=allowed&(ids==anchors[:,1-side,None])
    elif rule=="strict":
        allowed=allowed&(v>0).all(0)
    elif rule!="all":
        raise ValueError("Unknown challenge")
    lower=v.mean(0)-v.std(0,unbiased=False)
    best,idx=lower.masked_fill(~allowed,-torch.inf).max(1)
    return torch.where(best>0,idx,anchor)


def choose(key,z,moves,scores):
    cfg=config(key)
    idx=select(scores[...,:N],scores[0,...,N].long(),REFS.index(cfg["reference"]),cfg["rule"])
    w=F.one_hot(idx,N)[:,1:].to(scores)
    return z+(w[:,:,None]*moves).sum(1),w


class Recovery(nn.Module):
    def __init__(self,key,n):
        super().__init__()
        self.key=key
        self.library=base.Library(n)
        self.avp=av.Value()
        self.srk=risk.Risk("SRK1")
        self.head=Comparator()

    @torch.no_grad()
    def measure(self,y):
        z,moves,x=self.library(y)
        original=x[:,:20,:av.FEATURES]
        a=av.utility(self.avp(original),"twins")
        fix,harm=risk.probabilities(self.srk(original),True)
        s=fix-harm
        return z,moves,features(z,moves,x,a,s),references(a,s)

    @torch.no_grad()
    def proposals(self,y):
        z,moves,x,ref=self.measure(y)
        values=utility(self.head(x,ref))
        scores=torch.cat((values,ref[None,:,:,None].expand(FOLDS,-1,-1,-1).to(values)),-1)
        return z,moves,scores

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]
