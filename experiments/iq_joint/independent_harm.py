"""Independent recovery opportunities and harm estimates for two fixed reference actions."""
import math
import torch
from torch import nn
from torch.nn import functional as F
import relative_action as prior
from relative_action import FOLDS,FEATURES,N,REFS,av
from feature_rank import waveform
from panel import INDEPENDENT_HARM_ARMS as ARMS

RULES=("gain","veto","rerank","legacy","new","other")
COUNT=2*len(RULES)
WIDTH=80


def first(key):
    if key not in ARMS:
        raise ValueError("Unknown independent harm policy")
    return ARMS[ARMS.index(key)//COUNT*COUNT]


def group(key):
    i=ARMS.index(first(key))
    return ARMS[i:i+COUNT]


def config(key):
    i=ARMS.index(first(key))//COUNT
    r=ARMS.index(key)%COUNT
    return dict(signal=bool(i&1),hard=bool(i&2),reference=REFS[r//6],rule=RULES[r%6],
                guide="joint_sequence_response")


class PacketEncoder(nn.Module):
    """A separate contextual encoder in each tower and each source-receiver fold."""
    def __init__(self,signal):
        super().__init__()
        self.signal=signal
        self.action=nn.Sequential(av.FoldLinear(FEATURES,WIDTH),nn.SiLU(),
                                  av.FoldLinear(WIDTH,WIDTH),nn.SiLU())
        self.patch=nn.Sequential(av.FoldLinear(128,48),nn.SiLU())
        self.neighbors=nn.Sequential(av.FoldLinear(3*48,48),nn.SiLU())
        self.cue=av.FoldLinear(96,2*WIDTH)

    def forward(self,x,iq):
        b=len(x)
        h=self.action(x.flatten(0,1)[None].expand(FOLDS,-1,-1)).reshape(FOLDS,b,N,WIDTH)
        if self.training or self.signal:
            a=iq.reshape(b,8,16,16).transpose(1,2).reshape(b*16,128)
            v=self.patch(a[None].expand(FOLDS,-1,-1)).reshape(FOLDS,b,16,48)
            pad=F.pad(v,(0,0,1,1))
            local=torch.cat((pad[:,:,:-2],v,pad[:,:,2:]),3)
            v=v+self.neighbors(local.flatten(1,2)).view_as(v)
            gain,offset=self.cue(torch.cat((v.mean(2),v.amax(2)),2)).chunk(2,2)
            h=h+float(self.signal)*(h*gain.tanh()[:,:,None]+offset[:,:,None])
        return h


def pair(h,indices):
    anchors=h.gather(2,indices[None,:,:,None].expand(FOLDS,-1,-1,h.shape[-1]))
    return h[:,:,None].expand(-1,-1,2,-1,-1),anchors[:,:,:,None].expand(-1,-1,-1,N,-1)


class Opportunity(nn.Module):
    def __init__(self,signal):
        super().__init__()
        self.encoder=PacketEncoder(signal)
        self.event=nn.Sequential(av.FoldLinear(3*WIDTH,64),nn.SiLU(),av.FoldLinear(64,1))
        self.point=nn.Sequential(av.FoldLinear(WIDTH,64),nn.SiLU(),av.FoldLinear(64,5))

    def forward(self,x,indices,iq):
        h=self.encoder(x,iq)
        a,b=pair(h,indices)
        symmetric=torch.cat(((a-b).abs(),a+b,a*b),-1)
        change=self.event(symmetric.flatten(1,3)).reshape(FOLDS,len(x),2,N)
        value=self.point(h.flatten(1,2)).reshape(FOLDS,len(x),N,5)
        # Interchanging the two actions preserves change and negates the preference.
        candidate,ref=pair(value,indices)
        return change,candidate-ref


class Protection(nn.Module):
    def __init__(self,signal):
        super().__init__()
        self.encoder=PacketEncoder(signal)
        self.match=nn.Sequential(av.FoldLinear(2*WIDTH,64),nn.SiLU(),av.FoldLinear(64,1))
        self.harm=nn.Sequential(av.FoldLinear(3*WIDTH,64),nn.SiLU(),av.FoldLinear(64,1))

    def forward(self,x,indices,iq):
        h=self.encoder(x,iq)
        a,b=pair(h,indices)
        refs=b[:,:,:,0]
        context=h.mean(2,True).expand_as(refs)
        good=self.match(torch.cat((refs,context),3).flatten(1,2)).reshape(FOLDS,len(x),2)
        relative=torch.cat((b,a-b,(a-b).abs()),4)
        harm=self.harm(relative.flatten(1,3)).reshape(FOLDS,len(x),2,N)
        return good[:,:,:,None].expand_as(harm),harm


class Comparator(nn.Module):
    def __init__(self,signal):
        super().__init__()
        self.signal=signal
        self.opportunity=Opportunity(signal)
        self.protector=Protection(signal)

    def forward(self,x,indices,iq):
        event,effect=self.opportunity(x,indices,iq)
        match,harm=self.protector(x,indices,iq)
        return torch.cat((event[...,None],effect,match[...,None],harm[...,None]),4)


def probabilities(raw):
    change=(raw[...,0]-math.log(av.BOOST)).sigmoid()
    winner=raw[...,1].sigmoid()
    risk=raw[...,6].sigmoid()*(raw[...,7]-math.log(av.BOOST)).sigmoid()
    return change*winner,change*(1-winner),risk


def loss_terms(raw,target,indices,rx,importance,*,reducer=None):
    delta=prior.relative(target,indices)
    positive=delta[...,0]>0
    negative=delta[...,0]<0
    discord=(positive|negative).float()
    ok=target[:,:,0].gather(1,indices)
    mask=(torch.arange(FOLDS,device=rx.device)[:,None]!=rx[None]).float()
    valid=torch.arange(N,device=rx.device)[None,None,:]!=indices[:,:,None]
    def bce(logit,truth,boost=1.):
        return F.binary_cross_entropy_with_logits(logit,truth.float()[None].expand_as(logit),
                  reduction="none",pos_weight=logit.new_tensor(boost))
    def reduce(cost,weight):
        per=(cost*valid[None]).sum((2,3))/(2*(N-1))
        return (per*mask*weight[None]).sum(1)/mask.sum(1).clamp_min(1)
    event=bce(raw[...,0],discord,av.BOOST)
    rank=bce(raw[...,1],positive)*discord[None]*av.BOOST
    # The conditional loss only trains on references that match the paired clean decision.
    good=bce(raw[...,6],ok[:,:,None])
    bad=bce(raw[...,7],negative,av.BOOST)
    if reducer is None:
        benefit=reduce(event+rank,importance)
        protection=reduce(good+ok[None,:,:,None]*bad,importance)
    else:
        benefit,protection=reducer(raw,valid,rx,importance,event+rank,good+ok[None,:,:,None]*bad)
    # Margin, frozen joint and sequence branches, and exact no-added-noise response.
    goal=delta[...,[1,2,3,10]]*raw.new_tensor([1.,32.,32.,32.])
    residual=raw[...,2:6].tanh()-goal[None].tanh()
    auxiliary=reduce(residual.square().mean(4),importance.sqrt())
    left,right=slice(0,24),slice(24,48)
    recover,lose,risk=probabilities(raw)
    net=recover-lose-delta[None,...,0]
    hazard=risk-negative.float()[None]
    shared=mask[:,left]*mask[:,right]
    aligned=(valid[left]&valid[right])[None]
    def twins(diff):
        error=(diff[:,left]-diff[:,right]).square()
        avg=(error*aligned).sum((2,3))/aligned.sum((2,3)).clamp_min(1)
        return (avg*shared*importance[None,left].sqrt()).sum(1)/shared.sum(1).clamp_min(1)
    sign=twins(net)
    avoid=twins(hazard)
    return benefit+.5*auxiliary+.5*sign,protection+.5*avoid,torch.stack(
        (benefit.mean(),protection.mean(),auxiliary.mean(),sign.mean(),avoid.mean())).detach()


def objective(raw,target,indices,rx,importance,guide):
    left,right,stats=loss_terms(raw,target,indices,rx,importance)
    return left.sum()+right.sum(),stats


def scores(raw):
    gain,loss,independent=probabilities(raw)
    return torch.cat((gain-loss,gain-independent),-1)


def select(values,anchors,side,rule):
    gain,safety=values.split(N,dim=-1)
    if rule=="gain":
        return prior.select(gain,anchors,side,"all")
    a=gain[:,:,side]
    b=safety[:,:,side]
    primary=a.mean(0)-a.std(0,unbiased=False)
    guard=b.mean(0)-b.std(0,unbiased=False)
    ref=anchors[:,side]
    if rule=="veto":
        idx=prior.select(gain,anchors,side,"all")
        return torch.where(guard.gather(1,idx[:,None]).squeeze(1)>0,idx,ref)
    ids=torch.arange(N,device=values.device)[None]
    allowed=ids!=ref[:,None]
    if rule=="legacy":
        allowed=allowed&(ids<=20)
    elif rule=="new":
        allowed=allowed&(ids>20)
    elif rule=="other":
        allowed=allowed&(ids==anchors[:,1-side,None])
    elif rule!="rerank":
        raise ValueError("Unknown protection rule")
    net=torch.minimum(primary,guard).masked_fill(~allowed,-torch.inf)
    best,idx=net.max(1)
    return torch.where(best>0,idx,ref)


def choose(key,z,moves,values):
    cfg=config(key)
    idx=select(values[...,:-1],values[0,...,-1].long(),REFS.index(cfg["reference"]),cfg["rule"])
    w=F.one_hot(idx,N)[:,1:].to(values)
    return z+(w[:,:,None]*moves).sum(1),w


class Recovery(prior.Recovery):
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
