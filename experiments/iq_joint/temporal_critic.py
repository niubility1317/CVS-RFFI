"""Predict action benefit from ordered time segments and frequency bands."""
import torch
from torch import nn
from torch.nn import functional as F

from action_surface import FEATURES,grid,move,waveform,chart
from iq_inverse import power,delay
from packet_metric import MetricInverse
from panel import TEMPORAL_CRITIC_ARMS as ARMS
from risk_field import FoldLinear,FOLDS
from supported_repair import ValueHead


def design(key):
    if key not in ARMS:
        raise ValueError("Unknown response critic")
    i=ARMS.index(key)+1
    return i>=6,bool((i//3)%2),i%3


def origin(key):
    design(key)
    index=(ARMS.index(key)+1)//3*3
    return "PV1" if not index else "TC"+str(index)


def teacher_effect(pred,teacher):
    # Relative to the clean teacher, with no true transmitter label.
    conf,label=teacher.softmax(-1).max(-1)
    prob=pred.softmax(-1).gather(-1,label[:,None,None].expand(-1,pred.size(1),1)).squeeze(-1)
    correct=(pred.argmax(-1)==label[:,None]).float()
    utility=.5*(prob+correct)
    return conf[:,None,None]*(utility[:,None,1:]-utility[:,None,:1])


def temporal(frame,features):
    u,v,na,nb=frame
    a,z=waveform(u*na),waveform(v*nb)
    stats=[]
    for signal in (a,z,z-a):
        raw=signal.reshape(signal.size(0),16,-1)
        energy=power(raw)
        scalar=energy.mean(-1)+1.e-6
        r=raw/scalar.sqrt().unsqueeze(-1)
        stats.extend((scalar.log()/6.,(energy.amax(-1)/scalar).log1p()))
        for c in (r.mean(-1),r.square().mean(-1),
                  (r*delay(r,1).conj()).mean(-1),(r*delay(r,3).conj()).mean(-1)):
            stats.extend((c.real,c.imag))
    return torch.cat((features,torch.stack(stats,-1)),2)


def neighbors(x,periodic):
    prev=x.roll(1,1) if periodic else torch.cat((x[:,:1],x[:,:-1]),1)
    nxt=x.roll(-1,1) if periodic else torch.cat((x[:,1:],x[:,-1:]),1)
    return torch.cat((x,prev,nxt,x.mean(1,True).expand_as(x),
                      x.std(1,unbiased=False,keepdim=True).expand_as(x)),2)


class Critic(ValueHead):
    def __init__(self,key):
        time,effect,decision=design(key)
        if not time:
            super().__init__("PV1")
        else:
            nn.Module.__init__(self)
            self.register_buffer("actions",grid())
            self.rule=1
            self.local=False
            self.freq=nn.Sequential(FoldLinear(5*FEATURES,96),nn.SiLU())
            self.time=nn.Sequential(FoldLinear(5*30,80),nn.SiLU())
            # The eight-dimensional interaction is computed after pooling.
            self.left=FoldLinear(96,8)
            self.right=FoldLinear(80,8)
            self.head=nn.Sequential(FoldLinear(184,80),nn.SiLU(),FoldLinear(80,17))
        self.use_time=time
        self.decision=decision

    def augment(self,frame,x):
        return temporal(frame,x) if self.use_time else x

    def forward(self,x):
        if not self.use_time:
            return super().forward(x[...,:FEATURES])
        spectral=neighbors(x[...,:FEATURES],True)
        ordered=neighbors(x[...,FEATURES:],False)
        def encode(module,data):
            h=module(data.flatten(0,1)[None].expand(FOLDS,-1,-1))
            return h.reshape(FOLDS,data.size(0),16,-1).mean(2)
        f=encode(self.freq,spectral)
        t=encode(self.time,ordered)
        product=self.left(f).tanh()*self.right(t).tanh()
        raw=self.head(torch.cat((f,t,product),-1)).unsqueeze(2)
        good,bad,support=raw.split((8,8,1),-1)
        return F.softplus(good-2.),F.softplus(bad-2.),support

    def decide(self,outputs,ignore_support=False):
        good,bad,logit=outputs
        p=logit.sigmoid()
        if self.decision==1:
            p=(logit>=0.).float()
        elif self.decision==2:
            p=(2.*p-1.).relu()
        gain=good-bad
        values=torch.cat((torch.zeros_like(gain[...,:1]),gain),-1)
        step=(values/.07).softmax(-1)@self.actions
        return (step if ignore_support else step*p).mean(0)


class CriticInverse(nn.Module):
    def __init__(self,key,n,prior=None):
        super().__init__()
        self.prior=MetricInverse("PM0",n) if prior is None else prior
        self.prior.eval().requires_grad_(False)
        self.value=Critic(key)

    def source_omissions(self):
        return ["raw","full","reference","endpoint","force"]

    def forward(self,y,*,omit=""):
        a,z,frame,x=chart(self.prior,y)
        if omit=="reference":
            return a
        if omit=="endpoint":
            return z
        output=self.value(self.value.augment(frame,x))
        steps=self.value.decide(output,ignore_support=omit=="force")
        return waveform(move(frame,steps))
