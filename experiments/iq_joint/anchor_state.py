"""Separate the reliability of SIR1 from conditional rescue and injury rates."""
import math
import torch
from torch import nn
from torch.nn import functional as F
import twin_policy as prior
from risk_field import FOLDS,FoldLinear
from panel import ANCHOR_STATE_ARMS as ARMS

N=prior.N
BOOST=16.
RULES=("base_time","blend_time","constant_time","status_time",
       "combined_time","support_time","status_matched","status_all")


def first(key):
    return ARMS[ARMS.index(key)//8*8]


def group(key):
    i=ARMS.index(first(key))
    return ARMS[i:i+8]


def config(key):
    g,j=divmod(ARMS.index(key),8)
    return dict(branches=7,noise=True,twins=True,protect=True,
                anchor_features=bool(g%2),anchor_pairs=g>=2,rule=RULES[j])


def prior_rate(obs,ref,rx):
    hit=obs[torch.arange(len(rx),device=rx.device),ref,0]
    use=(torch.arange(FOLDS,device=rx.device)[:,None]!=rx[None]).float()
    return (use@hit)/use.sum(1)


class StatusNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.prior=prior.TwinSurface()
        self.stream=nn.Sequential(FoldLinear(prior.joint.FEATURES,128),nn.SiLU())
        self.anchor=nn.Sequential(FoldLinear(128+18,96),nn.SiLU(),FoldLinear(96,64),nn.SiLU())
        self.quality=FoldLinear(64,11)
        self.rates=nn.Sequential(FoldLinear(64,96),nn.SiLU(),FoldLinear(96,2*N))
        self.response=FoldLinear(18,2)
        self.register_buffer("constant",torch.full((FOLDS,),.5))

    def forward(self,x,ref):
        core=self.prior(x)
        taps=torch.cat(core,-1)
        anchor=taps[:,torch.arange(len(x),device=x.device),ref]
        h=self.stream(x[None].expand(FOLDS,-1,-1))
        state=self.anchor(torch.cat((h,anchor),2))
        q=self.quality(state)
        logit=self.rates(state).view(FOLDS,len(x),N,2)
        logit=logit+self.response((taps-anchor[:,:,None]).flatten(1,2)).view_as(logit)
        return core,q,logit,self.constant


def advantage(prob,logit):
    rescue,injury=(logit-math.log(BOOST)).sigmoid().unbind(-1)
    return (1.-prob)*rescue-prob*injury


def scores(out,ref,*,population=False):
    core,q,logit,constant=out
    base,shared,diff=prior.utilities(core,ref,population=population).unbind(-1)
    return torch.stack((base,.5*(base+shared+diff),advantage(constant[:,None,None],logit),
                        advantage(q[:,:,:1].sigmoid(),logit)),-1)


def objective(out,obs,stable,ref,rx,clean,proposals,weights,cfg,*,population=None):
    core,q,logit,_=out
    loss,stats=prior.objective(core,obs,stable,ref,rx,clean,proposals,weights,cfg,population=population)
    row=torch.arange(len(rx),device=rx.device)
    teacher=obs[row,ref]
    hit=teacher[:,0]
    allowed=(torch.arange(FOLDS,device=rx.device)[:,None]!=rx[None]).float()
    def reduce(v):
        return (v*allowed).sum(1)/allowed.sum(1)
    status=reduce(F.binary_cross_entropy_with_logits(q[...,0],hit[None].expand_as(q[...,0]),
                                                       reduction="none"))
    # Wrong anchors train only the rescue probability, correct ones only injury.
    target=(obs[:,:,0]-hit[:,None]).abs()
    conditional=torch.where(hit[None,:,None].bool(),logit[...,1],logit[...,0])
    per=F.binary_cross_entropy_with_logits(conditional,target[None].expand_as(conditional),
                                           pos_weight=obs.new_tensor(BOOST),reduction="none")
    rates=reduce(per.scatter(2,ref[None,:,None].expand(FOLDS,-1,1),0.).sum(2)/(N-1))
    margin=(teacher[:,1:2]/4.).tanh()
    align=(32.*(teacher[:,2:]-1.)).tanh()
    residual=q[...,1:9].tanh()-torch.cat((margin,align),1)[None]
    feature=reduce(.5*(residual[:,:,0].square()+residual[:,:,1:].square().mean(2)))
    # Compare two real noise draws on one channel, and the controlled substitution
    # of the no-added-noise donor on the same target and reference coefficients.
    e=q[...,0].sigmoid()-hit[None]
    p=prior.PAIRS
    both=allowed[:,:p]*allowed[:,p:2*p]
    contrast=((e[:,:p]-e[:,p:2*p]).square()*both).sum(1)/both.sum(1)
    change=teacher[:,:2]-stable[row,ref]
    goal=torch.stack((change[:,0],change[:,1].tanh()),1)
    donor=reduce((q[...,9:].tanh()-goal[None]).square().mean(2))
    added=.5*(status+rates)+.25*cfg["anchor_features"]*feature
    added=added+.25*cfg["anchor_pairs"]*(contrast+donor)
    total=loss+added.sum()
    stats[0]=total.detach()/FOLDS
    return total,torch.cat((stats,torch.stack([v.mean() for v in
                      (status,rates,feature,contrast,donor)]).detach()))


def select(values,ref,rule):
    base,blend,fixed,status=values.unbind(-1)
    raw={"base_time":base,"blend_time":blend,"constant_time":fixed,
         "combined_time":.5*(blend+status)}.get(rule,status)
    def lower(q):
        q=q.scatter(2,ref[None,:,None].expand(len(q),-1,1),0.)
        return q.mean(0)-q.std(0,unbiased=False)
    value=lower(raw)
    if rule=="support_time":
        value=torch.minimum(value,lower(blend))
    choices=[0,*prior.TIME]
    if rule=="status_matched":
        choices.extend(range(prior.joint.N,N))
    elif rule=="status_all":
        choices=list(range(N))
    ids=ref.new_tensor(choices)
    best,ix=value.index_select(1,ids).max(1)
    return torch.where(best>0,ids[ix],ref)


def choose(key,z,options,values):
    atoms,w,ref=options
    index=select(values,ref,config(key)["rule"])
    selected=w[torch.arange(len(z),device=z.device),index]
    return z+(selected[:,:,None]*atoms).sum(1),selected


class Recovery(prior.Recovery):
    def __init__(self,key,n):
        super().__init__(prior.ARMS[0],n)
        self.key=key
        self.head=StatusNet()

    @torch.no_grad()
    def proposals(self,y):
        z,opt,ctx=self.prepare(y)
        return z,opt,scores(self.head(ctx,opt[2]),opt[2])

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]
