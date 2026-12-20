"""Single-observation IQ corrections with independent controls for the residual subspace."""
import copy
import torch
from torch import nn
import window_action as previous
from window_action import independent, gain_edit, rms
from direct_paired import project
from panel import CONDITIONAL_RESIDUAL_ARMS as ARMS


RULES=("independent","global","unprojected","fixed_half","strata","twins","branches","combined")
N=len(RULES)


def first(key):
    return ARMS[ARMS.index(key)//N*N]


def group(key):
    j=ARMS.index(first(key))
    return ARMS[j:j+N]


def origin(key):
    return "CPK"+str(ARMS.index(first(key)))


def config(key):
    i=ARMS.index(key)%N
    return dict(rule=RULES[i],projection={1:"global",2:"none"}.get(i,"local_global"),
                fixed_half=i==3,strata=i>=4,twins=i in (5,7),branches=i in (6,7))


class Correction(nn.Module):
    def __init__(self,template,i):
        super().__init__()
        self.projection=config(ARMS[i])["projection"]
        self.extra=copy.deepcopy(template.extra)
        self.gains=None
        if i!=3:
            self.gains=copy.deepcopy(template)
            self.gains.extra=None

    def forward(self,a,d,features):
        if self.gains is None:
            weights=a.real.new_full((len(a),2,16),.5)
            base=.5*d.sum(1)
        else:
            base,weights,_=self.gains(a,d,features)
        re,im=self.extra(features[2]).chunk(2,1)
        v=(torch.complex(re,im)*features[3]).sum(1)*(.01*rms(a))
        if self.projection=="local_global":
            v=independent(a,d,v)
        elif self.projection=="global":
            v=project(a,v[:,None])[:,0]
        return base+v,weights,v


class Recovery(previous.Recovery):
    def __init__(self,key,n,source=None):
        # Preserve the precise R151 initialization of both the gains and novel direction.
        super().__init__(previous.ARMS[ARMS.index(key)],n,source)
        self.key=key
        self.heads=nn.ModuleList([Correction(self.heads[5],i) for i in range(N)])

    @torch.no_grad()
    def forward(self,y):
        a=self.parent(y)
        d,x=self.inputs(y,a)
        return a+self.heads[ARMS.index(self.key)%N](a,d,x)[0]


def select(key,weights):
    return torch.full((len(weights),),ARMS.index(key)%N+1,device=weights.device,dtype=torch.long)


def choose(key,a,waves,weights):
    return waves[:,ARMS.index(key)%N],select(key,weights)[:,None].float()
