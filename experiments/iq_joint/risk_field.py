"""Leave-one-source-receiver calibration of observation support and repair risk."""
import math
import torch
from torch import nn
from torch.nn import functional as F

from iq_inverse import delay, gradient, power
from packet_metric import MetricInverse
from panel import RISK_FIELD_ARMS as ARMS

BLOCK=64
FOLDS=5
FEATURES=26


def blocks(x):
    return x.reshape(*x.shape[:-1],-1,BLOCK)


def energy(x):
    return power(blocks(x)).mean(-1)


def cross(x,y):
    return (blocks(x)*blocks(y).conj()).real.mean(-1)


def log_power(x):
    return x.clamp_min(1.e-7).log()/6.


def observations(prior,y):
    a,terms,w,logits,state=prior.represent(y,details=True)
    delta=prior.apply_coef(torch.zeros_like(a),terms,w@prior.coef)
    clean,_,shift=logits.softmax(1).split(1,1)
    measured=y+shift*(delay(y,-24)-y)
    gap=shift*(torch.arange(y.size(1),device=y.device)>=y.size(1)-24).float()
    gap=blocks(gap).mean(-1)
    signal=energy(a)
    size=energy(delta)
    # Features in this path depend only on the current received packet.
    grouped=torch.stack([signal,size,energy(measured-a),energy(gradient(a)),
                         energy(gradient(delta)),energy(gradient(measured-a))],-1)
    scales=energy(terms).transpose(1,2)
    pairs=[]
    for i,j in ((0,1),(0,2),(1,2)):
        denom=((scales[:,:,i]+1.e-6)*(scales[:,:,j]+1.e-6)).sqrt()
        pairs.append(cross(terms[:,i],terms[:,j])/denom)
    geom=torch.stack([gap,cross(a,delta)/((signal+1.e-6)*(size+1.e-6)).sqrt(),
                      cross(measured-a,delta)/((grouped[:,:,2]+1.e-6)*(size+1.e-6)).sqrt(),
                      log_power(size/(signal+.001))],-1)
    packet=torch.cat((state,shift,clean),1)
    descriptors=torch.cat((log_power(grouped),log_power(scales),torch.stack(pairs,-1),geom,
                           packet[:,None].expand(-1,signal.size(1),-1)),2)
    return a,delta,descriptors,size,gap


class FoldLinear(nn.Module):
    def __init__(self,d,h):
        super().__init__()
        self.weight=nn.Parameter(torch.empty(FOLDS,d,h).uniform_(-1/math.sqrt(d),1/math.sqrt(d)))
        self.bias=nn.Parameter(torch.zeros(FOLDS,1,h))

    def forward(self,x):
        return torch.bmm(x,self.weight)+self.bias


class RiskNet(nn.Module):
    def __init__(self,key):
        super().__init__()
        if key not in ARMS:
            raise ValueError("Unknown risk arm")
        i=ARMS.index(key)
        self.packet=i<2
        self.conservative=bool(i%2)
        self.teacher=i>=4
        self.robust=i>=6
        self.learn=nn.Sequential(FoldLinear(FEATURES*2,48),nn.SiLU(),FoldLinear(48,48),
                                 nn.SiLU(),FoldLinear(48,5))

    def forward(self,features):
        local=features
        summary=local.mean(1,True)
        if self.packet:
            local=summary
        x=torch.cat((local,summary.expand_as(local)),-1)
        packed=x.flatten(0,1)[None].expand(FOLDS,-1,-1)
        raw=self.learn(packed).reshape(FOLDS,len(x),x.size(1),5)
        return torch.stack((raw[...,0].sigmoid(),raw[...,1].sigmoid()*.25,
                            raw[...,2],raw[...,3].sigmoid(),raw[...,4].tanh()),-1)

    def rule(self,heads,size,gap):
        # A learned conditional expectation and the total variance across source folds.
        mean,var,ln_noise,instability,risk=heads.unbind(-1)
        mu=mean.mean(0)
        spread=(var.mean(0)+mean.var(0,unbiased=False)+1.e-6).sqrt()
        if self.packet:
            size=size.mean(1,True)
            gap=gap.mean(1,True)
        if self.conservative:
            noise=(6*ln_noise.mean(0)).clamp(-14.,1.).exp()
            # Missing samples have no direct support. Else limit changes whose
            # magnitude is large relative to the estimated independent noise.
            support=noise+gap
            ratio=support/(support+size*(1.+instability.mean(0))+.00001)
            mu=(mu-.65*spread).clamp_min(0)*ratio
        if self.teacher:
            mu=mu*(1.-2.*risk.mean(0).relu()).clamp(.05,1.)
        return mu.clamp(0,1),spread


def risk_loss(model,heads,stats,rx):
    energy_delta,dot,variance,instability,risk=stats.unbind(-1)
    if model.packet:
        energy_delta,dot,variance,instability,risk=[
            q.mean(1,True) for q in (energy_delta,dot,variance,instability,risk)]
    slope=(dot/(energy_delta+1.e-6)).clamp(0,1)
    mean,var,ln_noise,unstable,damage=heads.unbind(-1)
    loss=(mean-slope).square()
    loss=loss+2.*(var-(slope-mean.detach()).square().clamp(0,.25)).square()
    loss=loss+.2*(ln_noise-log_power(variance)).square()+.1*(instability>=0)*(unstable-instability).square()
    if model.teacher:
        loss=loss+.35*(damage-risk).square()*(1.+risk.abs())
    per_packet=loss.mean(2)
    member=F.one_hot(rx,FOLDS).float()
    by_rx=per_packet@member/member.sum(0).clamp_min(1)
    # A fold never trains on its own receiver. We require the sampler to draw all five.
    active=~torch.eye(FOLDS,device=rx.device,dtype=torch.bool)
    valid=by_rx[active].reshape(FOLDS,FOLDS-1)
    if model.robust:
        return (.5*valid.mean(1)+.5*torch.logsumexp(valid*25.,1)/25.).mean()
    return valid.mean()


class RiskField(nn.Module):
    def __init__(self,key,n,prior=None):
        super().__init__()
        self.prior=prior if prior is not None else MetricInverse("PM0",n)
        self.prior.eval().requires_grad_(False)
        self.risk=RiskNet(key)

    def source_omissions(self):
        return ["raw","full","reference","unprotected"]

    def forward(self,y,*,omit=""):
        ref,delta,feat,size,gap=observations(self.prior,y)
        if omit=="reference":
            return ref
        if omit=="unprotected":
            return ref+delta
        alpha,_=self.risk.rule(self.risk(feat),size,gap)
        if alpha.size(1)>1:
            alpha=F.interpolate(alpha[:,None],size=y.size(1),mode="linear",align_corners=False).squeeze(1)
        return ref+alpha*delta
