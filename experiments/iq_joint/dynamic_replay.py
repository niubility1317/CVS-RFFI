"""Shared architecture for dynamic source replay and train-only local targets."""
import torch
from torch import nn
import packet_diversity as pdv
import raw_return as raw
from joint_outcomes import Response,prediction,N,FOLDS
from panel import DYNAMIC_REPLAY_ARMS as ARMS


def first(key):
    return ARMS[ARMS.index(key)//4*4]


def group(key):
    start=ARMS.index(first(key))
    return ARMS[start:start+4]


def config(key):
    i,j=divmod(ARMS.index(key),4)
    return dict(replay=("fresh","retain","hard","fresh","fresh","fresh")[i],
                physical=i in (3,5),fingerprint=i in (4,5),pairwise=False,reversal=False,
                rank=16,rule=raw.RULES[j])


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
