"""Evaluate discrete correction waveforms before deciding whether to keep the prior."""
import torch
from torch import nn
from torch.nn import functional as F
import action_value as av
import signed_risk as risk
from multi_direction import FieldNet,rms
from panel import STEP_CHOICE_ARMS as ARMS

SOURCES=("MDR20","MDR28")
RULES=("probability","full","positive","signed","all","old","challenge","protected")
FEATURES=av.FEATURES+3
ACTIONS=60


def first(key):
    if key not in ARMS:
        raise ValueError("Unknown discrete step row")
    return ARMS[ARMS.index(key)&~7]


def group(key):
    pos=ARMS.index(first(key))
    return ARMS[pos:pos+8]


def config(key):
    i=ARMS.index(first(key))//8
    return dict(factor=bool(i&1),balanced=bool(i&2),rule=RULES[ARMS.index(key)%8])


def new_moves(z,d,p,log_size):
    factors=torch.cat((p.new_tensor([-1.,.5,1.,2.]).expand(len(p),4),p[:,None]),1)
    amp=rms(z)*log_size.clamp(-18.,0.).exp()[:,None]
    return (d[:,:,None]*amp[:,None,None]*factors[:,None,:,None]).flatten(1,2)


def combine_features(old,a,b):
    stacked=torch.stack((old,a,b),1)
    family=torch.eye(3,device=old.device,dtype=old.dtype)[None,:,None].expand(len(old),3,20,3)
    return torch.cat((stacked,family),3).flatten(1,2)


class Library(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.original=av.Proposals(n)
        self.directions=nn.ModuleList(FieldNet() for _ in SOURCES)
        self.eval().requires_grad_(False)

    @property
    def base(self):
        return self.original.base

    @torch.no_grad()
    def extensions(self,y,z):
        dsp=self.original.dsp
        raw=dsp(y/rms(y))
        prior=dsp(z)
        output=[]
        for net in self.directions:
            fields,routes,logit,size,_=net(raw,prior)
            weights,p=routes.softmax(1),logit.sigmoid()
            with torch.inference_mode(False),torch.enable_grad():
                u=z.detach().clone().requires_grad_(True)
                rep=dsp(u)
                jac=[torch.autograd.grad(rep,u,fields[:,j],retain_graph=j<3)[0] for j in range(4)]
            v=torch.stack(jac,1)
            d=v/v.abs().square().mean(2,True).sqrt().clamp_min(1.e-15)
            moves=new_moves(z,d,p,size)
            edits=(z[:,None]+moves).flatten(0,1)
            encoded=torch.cat([dsp(q) for q in edits.split(128 if dsp.n==8192 else 2048)])
            prob=torch.cat((weights,p[:,None].expand(-1,4)),1)
            log_size=size.clamp(-18.,0.)
            gated=log_size+p.clamp_min(1.e-12).log()
            steps=torch.stack((log_size,gated),1).repeat_interleave(4,dim=1)
            agreement=(d.conj()*d.roll(1,1)).real.mean(2)
            features=av.observations(y,z,moves,raw,prior,encoded,prob,steps,agreement)
            # Replace the legacy five-by-four action identity with four-by-five coordinates.
            k=torch.arange(20,device=z.device)
            code=torch.cat((F.one_hot(k//5,4),F.one_hot(k%5,5)),1)
            features[:,:,-12:-3]=code.to(features)
            output.append((moves,features))
        return output

    @torch.no_grad()
    def forward(self,y):
        z,m,x=self.original(y)
        (m1,x1),(m2,x2)=self.extensions(y,z)
        return z,torch.cat((m,m1,m2),1),combine_features(x,x1,x2)


class Utility(nn.Module):
    def __init__(self,key):
        super().__init__()
        self.factor=config(key)["factor"]
        self.block=nn.Sequential(av.FoldLinear(FEATURES,96),nn.SiLU(),av.FoldLinear(96,96),nn.SiLU())
        self.read=nn.Sequential(av.FoldLinear(288,64),nn.SiLU(),av.FoldLinear(64,4))

    def forward(self,x):
        b=len(x)
        v=x.flatten(0,1)[None].expand(av.FOLDS,-1,-1)
        h=self.block(v).reshape(av.FOLDS,b,3,20,96)
        family=h.mean(3,True)
        common=family.mean(2,True)
        rows=torch.cat((h,family.expand_as(h),common.expand_as(h)),4)
        raw=self.read(rows.flatten(1,3)).reshape(av.FOLDS,b,ACTIONS,4)
        if self.factor:
            raw=torch.cat((raw[:,:,:,:1].mean(2,True).expand(-1,-1,ACTIONS,-1),raw[:,:,:,1:]),-1)
        return raw


def decision_loss(net_output,t,prior,rx,label,factor):
    # The source teacher supplies outcomes of the actual waveforms, including doing nothing.
    fix,harm=risk.probabilities(net_output,factor)
    logits=F.pad(32.*(fix-harm),(1,0))
    event=t[...,0]
    gains=F.pad((event==1).float()-(event==2).float(),(1,0))
    optimal=gains==gains.max(1,True).values
    # Only informative packets and only training receivers of the corresponding fold.
    mask=(torch.arange(av.FOLDS,device=rx.device)[:,None]!=rx[None])&~optimal.all(1)[None]
    relation=(label[:,None]==label[None])&(prior[:,None]==prior[None])
    counts=(mask.float()@relation.float()).clamp_min(1)
    weights=mask.float()/counts
    loss=logits.logsumexp(2)-logits.masked_fill(~optimal[None],-torch.inf).logsumexp(2)
    return ((loss*weights).sum(1)/weights.sum(1).clamp_min(1)).sum()


def objective(raw,t,prior,rx,label,cfg):
    loss,parts=risk.objective(raw,t,prior,rx,dict(factor=cfg["factor"],ranking=False))
    decision=decision_loss(raw,t,prior,rx,label,cfg["factor"]) if cfg["balanced"] else loss.new_zeros(())
    return loss+.1*decision,torch.cat((parts[:2],decision.detach().view(1)/av.FOLDS))


def mask_for(rule,device):
    k=torch.arange(ACTIONS,device=device)
    new=k>=20
    step=k%5
    if rule=="old":
        return ~new
    if rule=="probability":
        return new&(step==4)
    if rule=="full":
        return new&(step==2)
    if rule=="positive":
        return new&(step>=1)&(step<=3)
    if rule=="signed":
        return new&(step!=4)
    if rule in ("all","challenge","protected"):
        return torch.ones_like(new)
    raise ValueError("Unknown candidate policy")


def select(rule,values,incumbent):
    # Incumbent is the integer index of the frozen AVP14 action; zero is SFD11.
    lower=values.mean(0)-values.std(0,unbiased=False)
    lower=lower.masked_fill(~mask_for(rule,values.device)[None],-torch.inf)
    candidate=F.pad(lower,(1,0)).argmax(1)
    if rule in ("challenge","protected"):
        score=F.pad(values,(1,0))
        def at(index):
            return score.gather(2,index[None,:,None].expand(len(score),-1,1)).squeeze(2)
        gain=at(candidate)-at(incumbent)
        allowed=gain.mean(0)>gain.std(0,unbiased=False)
        if rule=="protected":
            allowed=allowed&(gain>0).all(0)
        candidate=torch.where(allowed,candidate,incumbent)
    return F.one_hot(candidate,ACTIONS+1)[:,1:].to(values)


def choose(key,z,moves,scores):
    values=scores[...,:ACTIONS]
    old=scores[...,ACTIONS:]
    incumbent=F.pad(old.mean(0)-old.std(0,unbiased=False),(1,0)).argmax(1)
    weights=select(config(key)["rule"],values,incumbent)
    return z+(weights[:,:,None]*moves).sum(1),weights


class Recovery(nn.Module):
    def __init__(self,key,n):
        super().__init__()
        self.key=key
        self.library=Library(n)
        self.incumbent=av.Value()
        self.head=Utility(key)

    def proposals(self,y):
        z,moves,x=self.library(y)
        fix,harm=risk.probabilities(self.head(x),self.head.factor)
        baseline=av.utility(self.incumbent(x[:,:20,:av.FEATURES]),"twins")
        return z,moves,torch.cat((fix-harm,baseline),2)

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]
