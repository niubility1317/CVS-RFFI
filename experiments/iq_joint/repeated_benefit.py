"""Conditional spectral repair from matched independent channel interventions."""
import torch
from torch import nn
from torch.nn import functional as F
from supported_repair import IMPACT,ValueHead,ValueInverse
from panel import REPEATED_BENEFIT_ARMS as ARMS
from risk_field import FoldLinear,FOLDS
from action_surface import FEATURES,grid
from packet_metric import MetricInverse


def design(key):
    if key not in ARMS:
        raise ValueError("Unknown matched intervention")
    i=ARMS.index(key)+1
    return i>=6,i%6>=3,i%3


def pair_index(meta):
    # Codes 18..23 are redraws of noise on channels 0..5. Their independent
    # counterpart must therefore be 6..11, never the original channel.
    ids,rx,code,scene=meta.unbind(1)
    order=(25*ids+code).argsort().view(-1,25)
    if (not torch.equal(code[order],torch.arange(25).expand_as(order)) or
        not (ids[order]==ids[order[:,:1]]).all() or
        not (rx[order]==rx[order[:,:1]]).all() or len(ids.unique())!=len(order)):
        raise ValueError("Missing, duplicated or cross-receiver packet")
    others=torch.tensor([6,7,8,9,10,11,0,1,2,3,4,5,13,12,15,14,17,16,6,7,8,9,10,11,24])
    pair=torch.empty_like(ids)
    pair[order]=order[:,others]
    if not torch.equal(scene[pair],scene) or not torch.equal(code==24,scene==-1):
        raise ValueError("Paired interventions must share a scene")
    return pair


def supervision(whole,identity,pair,rule):
    responsive=identity.amax(-1,True)>=IMPACT
    if rule==0:
        active=responsive
    elif rule==1:
        # By construction the best of nine normalized identity costs is zero.
        active=identity[...,:1]>=IMPACT
    elif rule==2:
        active=responsive&responsive[pair]
    else:
        raise ValueError("Unknown response label")
    gain=.4*(whole[...,:1]-whole[...,1:])+.6*(identity[...,:1]-identity[...,1:])
    return gain,active.float(),responsive.float()


class AttentiveHead(ValueHead):
    """Four normalized spectral pooling functions per receiver fold."""
    def __init__(self):
        nn.Module.__init__(self)
        self.register_buffer("actions",grid())
        self.rule=1
        self.local=False
        self.encode=nn.Sequential(FoldLinear(FEATURES*5,96),nn.SiLU())
        self.select=FoldLinear(96,4)
        self.readout=nn.Sequential(FoldLinear(192,80),nn.SiLU(),FoldLinear(80,17))

    def forward(self,x):
        mean=x.mean(1,True).expand_as(x)
        std=x.std(1,keepdim=True,unbiased=False).expand_as(x)
        f=torch.cat((x,x.roll(1,1),x.roll(-1,1),mean,std),2)
        state=self.encode(f.flatten(0,1)[None].expand(FOLDS,-1,-1))
        weights=self.select(state).reshape(FOLDS,x.size(0),16,4,1).softmax(2)
        bands=state.reshape(FOLDS,x.size(0),16,4,24)
        summary=torch.cat((bands.mean(2),(weights*bands).sum(2)),2).flatten(2)
        raw=self.readout(summary).unsqueeze(2)
        good,bad,support=raw.split((8,8,1),-1)
        return F.softplus(good-2.),F.softplus(bad-2.),support


def make_head(key):
    return AttentiveHead() if design(key)[1] else ValueHead("PV1")


def loss_fn(outputs,gain,active,rx):
    good,bad,admit=outputs
    error=(good-gain.relu()).square()+(bad-(-gain).relu()).square()
    ce=F.binary_cross_entropy_with_logits(admit,active.unsqueeze(0).expand_as(admit),reduction="none")
    keep=(rx[None,:]!=torch.arange(FOLDS,device=rx.device)[:,None])[:,:,None,None]
    accepted=keep*active[None]
    risk=(error.mean(-1,True)*accepted).sum((1,2,3))/accepted.sum((1,2,3)).clamp_min(1)
    return (risk+.04*(ce*keep).mean((1,2,3))).mean()


class RepeatedInverse(ValueInverse):
    def __init__(self,key,n,prior=None):
        nn.Module.__init__(self)
        self.prior=MetricInverse("PM0",n) if prior is None else prior
        self.prior.eval().requires_grad_(False)
        self.value=make_head(key)
