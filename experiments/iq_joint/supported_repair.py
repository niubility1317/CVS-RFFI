"""Learn conditional action values and an explicit probability of keeping the anchor."""
import torch
from torch import nn
from torch.nn import functional as F

from panel import SUPPORTED_REPAIR_ARMS as ARMS
from risk_field import FoldLinear,FOLDS
from action_surface import chart,grid,waveform,move,FEATURES
from packet_metric import MetricInverse

IMPACT=.05


def targets(features,labels,local,rule):
    band,whole,identity,noise,_=labels
    wave=band if local else whole
    # Pair each intervention with the zero correction on this exact observation.
    gain=.4*(wave[...,:1]-wave[...,1:])+.6*(identity[...,:1]-identity[...,1:])
    # Compare the received noise power to the actual full-step displacement.
    n=(6*noise).exp()
    strength=(6*features[:,:,2:3]).exp()
    if not local:
        n=n.mean(1,True)
        strength=strength.mean(1,True)
    affected=identity.amax(-1,True)-identity.amin(-1,True)>=IMPACT
    valid=torch.ones_like(strength,dtype=torch.bool)
    if rule&1:
        valid=valid&affected
    if rule&2:
        valid=valid&(n>=strength)
    return gain,valid.float()


class ValueHead(nn.Module):
    def __init__(self,key):
        super().__init__()
        if key not in ARMS:
            raise ValueError("Unknown benefit model")
        self.local=ARMS.index(key)>=4
        self.rule=ARMS.index(key)%4
        self.register_buffer("actions",grid())
        # Neighbor bands, this band and global moments. Independent weights in each fold.
        self.head=nn.Sequential(FoldLinear(FEATURES*5,96),nn.SiLU(),FoldLinear(96,80),
                                nn.SiLU(),FoldLinear(80,17))

    def forward(self,x):
        avg=x.mean(1,True).expand_as(x)
        std=x.std(1,keepdim=True,unbiased=False).expand_as(x)
        f=torch.cat((x,x.roll(1,1),x.roll(-1,1),avg,std),2)
        packed=f.flatten(0,1)[None].expand(FOLDS,-1,-1)
        raw=self.head(packed).reshape(FOLDS,len(x),16,17)
        if not self.local:
            raw=raw.mean(2,True)
        good,bad,support=raw.split((8,8,1),-1)
        return F.softplus(good-2.),F.softplus(bad-2.),support

    def decide(self,outputs,ignore_support=False):
        good,bad,support=outputs
        weight=support.sigmoid()
        if not self.rule:
            weight=torch.ones_like(weight)
        gain=(good-bad)
        # Mix the fold-specific posteriors. Missing mass is assigned to (0,0).
        costs=torch.cat((torch.zeros_like(gain[...,:1]),gain),-1)
        posterior=(costs/.07).softmax(-1)
        steps=posterior@self.actions
        return (steps if ignore_support else steps*weight).mean(0)


def objective(net,outputs,features,labels,rx):
    good,bad,admit=outputs
    gain,valid=targets(features,labels,net.local,net.rule)
    # Unfavorable and favorable changes use distinct conditional means.
    error=(good-gain.relu()).square()+(bad-(-gain).relu()).square()
    logloss=F.binary_cross_entropy_with_logits(admit,valid.unsqueeze(0).expand_as(admit),reduction="none")
    keep=(rx[None,:]!=torch.arange(FOLDS,device=rx.device)[:,None])[:,:,None,None]
    active=keep*valid[None]
    loss=(error.mean(-1,True)*active).sum((1,2,3))/active.sum((1,2,3)).clamp_min(1)
    calibration=(logloss*keep).mean((1,2,3))
    return (loss+.04*calibration).mean()


class ValueInverse(nn.Module):
    def __init__(self,key,n,prior=None):
        super().__init__()
        self.prior=MetricInverse("PM0",n) if prior is None else prior
        self.prior.eval().requires_grad_(False)
        self.value=ValueHead(key)

    def source_omissions(self):
        return ["raw","full","reference","endpoint"]+(["force"] if self.value.rule else [])

    def forward(self,y,*,omit=""):
        a,z,frame,features=chart(self.prior,y)
        if omit=="reference":
            return a
        if omit=="endpoint":
            return z
        steps=self.value.decide(self.value(features),ignore_support=omit=="force")
        return waveform(move(frame,steps))
