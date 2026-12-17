"""Compare measured IQ edits by their effect on the paired clean identity."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from direction_student import Analysis,Predictor,pack,unpack,config as upstream
from noise_reentry import Recovery as Parent
from sample_field import rms
from noise_response import energy
from risk_field import FOLDS,FoldLinear
from panel import ACTION_VALUE_ARMS as ARMS

SOURCES=tuple("DGR"+str(i) for i in range(0,16,2))
FACTORS=(-1.,.5,1.,2.)
ACTIONS=20
FEATURES=72+16+4+5+4+3
LOSS=("margin","flips","joint","twins")
RULE=("best","positive","lower","mix")
BOOST=16.


def first(key):
    if key not in ARMS:
        raise ValueError("Unknown action comparison")
    return ARMS[ARMS.index(key)&~3]


def group(key):
    i=ARMS.index(first(key))
    return ARMS[i:i+4]


def design(key):
    i=ARMS.index(first(key))//4
    return LOSS[i],RULE[ARMS.index(key)%4]


def variations(steps):
    # Each pair compares the same direction head without and with twin training.
    pairs=steps.reshape(len(steps),4,2,-1).mean(2)
    basis=torch.cat((pairs,pairs.mean(1,keepdim=True)),1)
    return (basis[:,:,None]*steps.real.new_tensor(FACTORS)[None,None,:,None]).flatten(1,2)


def frame(x):
    return torch.view_as_complex(x.transpose(-1,-2).contiguous()).reshape(len(x),-1,8,32)


def observations(y,z,changes,raw,prior,edited,prob,size,agreements):
    b=len(z)
    # Observable patch energy and phase relation, before and after the exact edit.
    u=frame(raw)[:,None]
    v=frame(prior)[:,None]
    e=frame(edited).reshape(b,ACTIONS,-1,8,32)-v
    def power(a):
        return a.abs().square().mean((2,4)).clamp_min(1.e-16)
    def cross(a,c,pa,pc):
        w=(a.conj()*c).mean((2,4))/(pa*pc).sqrt()
        return [w.real,w.imag]
    pu,pv,pe=map(power,(u,v,e))
    local=[pu.log()*.1,pv.log()*.1,pe.log()*.1,*cross(u,v,pu,pv),*cross(v,e,pv,pe),*cross(u,e,pu,pe)]
    tiles=torch.cat([x.expand(-1,ACTIONS,-1) for x in local],2)
    shared=torch.cat((prob,size*.1,agreements),1)[:,None].expand(-1,ACTIONS,-1)
    ids=torch.arange(ACTIONS,device=z.device)
    treatment=torch.cat((F.one_hot(ids//4,5),F.one_hot(ids%4,4)),1).to(prob)[None].expand(b,-1,-1)
    shape=(changes.conj()*z[:,None]).mean(2)
    e0=rms(z)
    den=energy(changes.flatten(0,1)).sqrt().reshape(b,ACTIONS).clamp_min(1.e-12)
    corr=shape/(e0*den)
    effect=torch.stack(((den/e0).log()*.1,corr.real,corr.imag),2)
    return torch.cat((tiles,shared,treatment,effect),2)


class Proposals(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.base=Parent("NRE0",n)
        self.dsp=Analysis(n)
        self.heads=nn.ModuleList([Predictor(upstream(k)["rank"]) for k in SOURCES])
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self,y):
        z=self.base.baseline(y)
        raw=self.dsp(y/rms(y))
        prior=self.dsp(z)
        fields=[]
        prob=[]
        size=[]
        with torch.inference_mode(False),torch.enable_grad():
            u=z.detach().clone().requires_grad_(True)
            projected=self.dsp(u)
            for i,head in enumerate(self.heads):
                with torch.no_grad():
                    f,p,a=head(raw,prior) if i>=2 else head(pack(y/rms(y)),pack(z/rms(z)))
                g=torch.autograd.grad(projected,u,f,retain_graph=i<len(self.heads)-1)[0] if i>=2 else unpack(f)
                fields.append(g/energy(g).sqrt().clamp_min(1.e-15)[:,None])
                prob.append(p.sigmoid())
                size.append(a.clamp(-18.,0.))
        vectors=torch.stack(fields,1)
        p,a=torch.stack(prob,1),torch.stack(size,1)
        agreements=(vectors[:,::2].conj()*vectors[:,1::2]).real.mean(2)
        moves=variations(vectors*a.exp()[:,:,None]*rms(z)[:,None])
        candidate=(z[:,None]+moves).flatten(0,1)
        coded=torch.cat([self.dsp(t) for t in candidate.split(128 if self.dsp.n==8192 else 2048)])
        features=observations(y,z,moves,raw,prior,coded,p,a,agreements)
        return z,moves,features


class Value(nn.Module):
    def __init__(self):
        super().__init__()
        self.block=nn.Sequential(FoldLinear(FEATURES,96),nn.SiLU(),FoldLinear(96,96),nn.SiLU())
        self.read=nn.Sequential(FoldLinear(192,64),nn.SiLU(),FoldLinear(64,4))

    def forward(self,x):
        b,a=x.shape[:2]
        rows=x.flatten(0,1)[None].expand(FOLDS,-1,-1)
        h=self.block(rows).reshape(FOLDS,b,a,-1)
        summary=h.mean(2,True).expand_as(h)
        return self.read(torch.cat((h,summary),3).flatten(1,2)).reshape(FOLDS,b,a,4)


def objective(pred,target,rx,kind):
    # Categories: unchanged, corrected, damaged, followed by signed margin change.
    event=target[:,:,0].long()
    margin=target[:,:,1]
    mask=(torch.arange(FOLDS,device=rx.device)[:,None]!=rx[None]).float()
    logits=pred[...,:3]
    ce=-logits.log_softmax(-1).gather(3,event[None,:,:,None].expand(FOLDS,-1,-1,1)).squeeze(-1)
    ce=ce*torch.where(event==0,1.,BOOST)
    estimate=pred[...,3].tanh()
    delta=estimate-margin[None]
    cost=ce if kind=="flips" else delta.square() if kind=="margin" else ce+delta.square()
    scalar=(cost.mean(2)*mask).sum(1)/mask.sum(1).clamp_min(1.)
    contrast=scalar.new_zeros(FOLDS)
    if kind=="twins":
        a,b=slice(0,24),slice(24,48)
        # Only within-channel differences are supervised. A shared repair may be useful twice.
        diff=delta[:,a]-delta[:,b]
        events=logits.softmax(-1)
        signal=events[...,1]-events[...,2]
        truth=(event==1).float()-(event==2).float()
        resid=(signal[:,a]-signal[:,b])-(truth[a]-truth[b])[None]
        pair_cost=diff.square()+resid.square()
        both=mask[:,a]*mask[:,b]
        contrast=(pair_cost.mean(2)*both).sum(1)/both.sum(1).clamp_min(1.)
    total=scalar+.5*contrast
    return total.sum(),torch.stack((scalar.mean(),contrast.mean())).detach()


def utility(pred,kind):
    if kind=="margin":
        return pred[...,3].tanh()
    unbiased=pred[...,:3]-pred.new_tensor([0.,math.log(BOOST),math.log(BOOST)])
    distribution=unbiased.softmax(-1)
    return distribution[...,1]-distribution[...,2]


def weights(scores,rule):
    mu=scores.mean(0)
    sigma=scores.std(0,unbiased=False)
    if rule=="positive":
        mu=mu.masked_fill((torch.arange(ACTIONS,device=mu.device)%4==0)[None],-torch.inf)
    if rule=="lower":
        mu=mu-sigma
    if rule=="mix":
        scores=(mu-.5*sigma).relu()
        return scores/scores.sum(1,True).clamp_min(1.e-12)
    # Zero always wins a tie against any measured edit.
    index=F.pad(mu,(1,0)).argmax(1)
    return F.one_hot(index,ACTIONS+1)[:,1:].to(mu)


def choose(key,z,moves,scores):
    w=weights(scores,design(key)[1])
    return z+(w[:,:,None]*moves).sum(1),w


class Recovery(nn.Module):
    def __init__(self,key,n):
        super().__init__()
        self.key=key
        self.library=Proposals(n)
        self.head=Value()

    def proposals(self,y):
        z,moves,x=self.library(y)
        return z,moves,utility(self.head(x),design(self.key)[0])

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]
