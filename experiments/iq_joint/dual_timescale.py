"""Stable and realization-specific confidence gains, estimated from one received packet."""
import math
import torch
from torch import nn
import packet_diversity as pdv
import raw_return as raw
import joint_outcomes as prior
from margin_transfer import LOCAL,N,FOLDS
from risk_field import FoldLinear
from panel import DUAL_TIMESCALE_ARMS as ARMS

BOOST=12.


def first(key):
    return ARMS[ARMS.index(key)//4*4]


def group(key):
    start=ARMS.index(first(key))
    return ARMS[start:start+4]


def config(key):
    i,j=divmod(ARMS.index(key),4)
    return dict(mode=("stable","instant","average","centered","sequence","shrink")[i],
                stable=i!=1,instant=i!=0,center=i>=3,sequence=i in (1,2,4,5),
                shrink=i==5,pairwise=False,reversal=False,rank=16,rule=raw.RULES[j])


def expectation(logits):
    bias=logits.new_tensor([0.,math.log(BOOST),math.log(BOOST)])
    p=(logits-bias).softmax(-1)
    return p[...,1]-p[...,2]


def components(output,cfg):
    state,current,seq=output[:3]
    mu=expectation(state[...,:3])
    variance=state[...,3].sigmoid()
    offset=expectation(current)*(2. if cfg["center"] else 1.)
    if cfg["shrink"]:
        weight=variance/(variance+mu.square()+1.e-4)
    else:
        weight=torch.ones_like(variance)
    if cfg["center"]:
        score=mu+weight*offset
    elif cfg["mode"]=="average":
        score=.5*(mu+offset)
    elif cfg["stable"]:
        score=mu
    else:
        score=offset
    return score.clamp(-1.,1.),mu,offset,variance,seq,weight


class Response(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=prior.Response()
        self.steady=nn.Sequential(FoldLinear(96,64),nn.SiLU(),FoldLinear(64,4))
        self.down=FoldLinear(LOCAL,16)
        self.modulate=FoldLinear(96,16)
        self.local=nn.Sequential(FoldLinear(112,64),nn.SiLU())
        self.feature=FoldLinear(64,1)
        self.effect=FoldLinear(65,3)
        self.read=nn.Identity()

    def forward(self,x,d):
        out,h=self.base(x,d,auxiliary=self.read)
        z=h.flatten(1,2)
        state=self.steady(z)
        inp=d.flatten(0,1)[None].expand(FOLDS,-1,-1)
        low=self.down(inp)*self.modulate(z).tanh()
        local=self.local(torch.cat((z,low),2))
        sequence=self.feature(local).tanh()
        current=self.effect(torch.cat((local,sequence),2))
        return (state.reshape(FOLDS,len(x),N,4),current.reshape(FOLDS,len(x),N,3),
                sequence.reshape(FOLDS,len(x),N),*out)


def prediction(output,cfg):
    value=components(output,cfg)[0]
    protection=prior.prediction(output[3:],cfg)[...,1:]
    return torch.cat((value[...,None],protection),3)


def select(key,scores):
    return raw.select(raw.ARMS[ARMS.index(key)%4],scores)


def choose(key,a,waves,scores):
    return raw.choose(raw.ARMS[ARMS.index(key)%4],a,waves,scores)


class Recovery(raw.Recovery):
    def __init__(self,key,n):
        nn.Module.__init__(self)
        first(key)
        self.key=key
        self.parent=pdv.Recovery("PDV4",n)
        self.risk=Response()

    @torch.no_grad()
    def proposals(self,y):
        a,waves,x,d=self.observe(y)
        return a,waves,prediction(self.risk(x,d),config(self.key))

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]
