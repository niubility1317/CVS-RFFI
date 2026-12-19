"""Selective local restoration anchored to PDV4 with an explicit unchanged action."""
import torch
from torch import nn
from torch.nn import functional as F
from risk_field import FoldLinear,FOLDS
from detail_residual import Recovery as Detail,render_pair,rms
from panel import EDIT_RISK_ARMS as ARMS

N=8
BLOCKS=16
FEATURES=BLOCKS*(32*2+10)
BOOST=32.
RULES=("mean","lower","protect","local_only")


def first(key):
    return ARMS[ARMS.index(key)//4*4]


def group(key):
    start=ARMS.index(first(key))
    return ARMS[start:start+4]


def config(key):
    i,j=divmod(ARMS.index(key),4)
    return dict(margins=i>=1,features=i>=2,paired=i==3,rule=RULES[j])


def directions(a,d):
    # Remove complex gain (including phase rotation) separately in each segment.
    u=a.reshape(len(a),BLOCKS,-1)
    v=d.reshape_as(u)
    gain=(v*u.conj()).sum(2,True)/u.abs().square().sum(2,True).clamp_min(1.e-12)
    local=(v-gain*u).reshape_as(a)
    axis=a/a.abs().clamp_min(1.e-8)
    radial=(local*axis.conj()).real*axis
    phase=local-radial
    bases=torch.stack((d,local,radial,phase),1)
    return torch.stack((bases,-bases),2).flatten(1,2)


def descriptors(y,a,b,d,h):
    scale=rms(a)
    u=a/scale
    v=d/scale
    e=(b-a)/scale
    raw=y/rms(y)
    corr=raw*u.conj()
    f=v*u.conj()
    obs=torch.stack((u.abs(),raw.abs(),corr.real,corr.imag,e.abs()*4.,
                     50.*f.real,50.*f.imag,50.*v.abs(),u.real,u.imag),1)
    summary=obs.reshape(len(a),10,BLOCKS,-1).mean(-1)
    levels=h.reshape(len(a),32,BLOCKS,-1)
    avg=levels.mean(3)
    std=levels.std(3,unbiased=False)
    # Per-packet normalization. The reader, channel and clean target never enter x.
    z=torch.cat((avg,std,summary),1).flatten(1)
    return F.layer_norm(z,(FEATURES,)).clamp(-6.,6.)


class Risk(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk=nn.Sequential(FoldLinear(FEATURES,192),nn.SiLU(),FoldLinear(192,128),nn.SiLU())
        self.head=FoldLinear(128,N*9+BLOCKS)

    def forward(self,x):
        h=self.trunk(x[None].expand(FOLDS,-1,-1))
        outputs=self.head(h)
        return outputs[:,:,:N*9].reshape(FOLDS,len(x),N,9),outputs[:,:,N*9:]


def prediction(pred,cfg):
    # Three outcomes were trained with a common weight boost on flips.
    prob=(pred[...,:3]-pred.new_tensor([1.,BOOST,BOOST]).log()).softmax(3)
    fix,harm=prob[...,1],prob[...,2]
    utility=fix-harm
    if cfg["margins"]:
        utility=utility+.015*pred[...,3].tanh()-.01*pred[...,4].sigmoid()
    if cfg["features"]:
        utility=utility+.015*pred[...,5:7].tanh().mean(-1)
    if cfg["paired"]:
        # Learn the common same-channel tendency and the change on this draw.
        utility=utility+.01*(pred[...,7].tanh()+pred[...,8].tanh())
    return torch.stack((utility,harm),3)


def select(key,scores):
    rule=config(key)["rule"]
    value,harm=scores.unbind(-1)
    if rule in ("protect","local_only"):
        value=value-.25*harm
    score=value.mean(0)
    if rule!="mean":
        score=score-value.std(0,unbiased=False)
    if rule=="local_only":
        score=score.masked_fill(torch.arange(N,device=score.device)[None]<2,-torch.inf)
    best,idx=score.max(1)
    return torch.where(best>0.,idx+1,0)


def choose(key,a,edits,scores):
    idx=select(key,scores)
    mask=(idx>0)[:,None]
    delta=edits[torch.arange(len(a),device=a.device),(idx-1).clamp_min(0)]
    return torch.where(mask,a+delta,a),idx[:,None].float()


class Recovery(nn.Module):
    def __init__(self,key,n):
        super().__init__()
        first(key)
        self.key=key
        self.detail=Detail("LDR12",n)
        self.risk=Risk()

    @torch.no_grad()
    def proposals(self,y):
        a,b=render_pair(*self.detail.parent.proposals(y))
        d,h=self.detail.editor(y,a,b)
        x=descriptors(y,a,b,d,h)
        pred,_=self.risk(x)
        return a,directions(a,d),prediction(pred,config(self.key))

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]
