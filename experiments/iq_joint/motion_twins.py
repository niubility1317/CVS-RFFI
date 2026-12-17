"""One-packet estimation of repair effects, with matched-noise training pairs."""
import torch
from torch import nn
from motion_field import (Motion,Recovery as Original,ARMS as PRIOR,describe,weights,
                          fields)
from coherent_consensus import phase_tie
from panel import MOTION_TWIN_ARMS as ARMS
from iq_inverse import power,delay
from risk_field import FOLDS
from temporal_critic import CriticInverse


def first(key):
    if key not in ARMS:
        raise ValueError("Unknown noise replay model")
    return ARMS[ARMS.index(key)&~1]


def design(key):
    index=ARMS.index(first(key))
    return bool(index&4),bool(index&2)


def group(key):
    index=ARMS.index(first(key))
    return ARMS[index:index+2]


def features(y,z,rich):
    x=describe(y,z)
    if not rich:
        return x
    zeros=torch.zeros_like(z[:,:1].real)
    direct,p=phase_tie(z,y,zeros)
    shifted,q=phase_tie(z,delay(y,-24),1.-zeros)
    residual=torch.where(q>p,shifted,direct)-z
    scale=power(z).mean(1,True).clamp_min(1.e-7).sqrt()
    def tiles(t):
        u=(t/scale).reshape(len(t),16,-1,16)
        return torch.fft.fft(u,norm="ortho")
    a,d=tiles(z),tiles(residual)
    signal=power(a).mean(2)
    innovation=power(d).mean(2)
    cross=(a.conj()*d).mean(2)/((signal+.002)*(innovation+.002)).sqrt()
    return torch.cat((x,signal.log1p(),(10*innovation).log1p(),cross.real,cross.imag),2)


def paired_order(info,gen):
    # Every source receiver contributes 960 matched pairs and 2,080 remaining draws.
    # A batch has two receivers so each held-out fold retains observations.
    rows=[]
    for rx in range(FOLDS):
        indices=(info[:,1]==rx).nonzero().flatten()
        if len(indices)!=4000:
            raise ValueError("Unmatched receiver count")
        ids,_,code,scene=info[indices].unbind(1)
        left=(code<6).nonzero().flatten()
        right=((code>=18)&(code<24)).nonzero().flatten()
        others=((code>=6)&(code<18)|(code==24)).nonzero().flatten()
        left=left[(ids[left]*25+code[left]).argsort()]
        right=right[(ids[right]*25+code[right]).argsort()]
        if not (len(left)==len(right)==960 and len(others)==2080 and
                torch.equal(ids[left],ids[right]) and torch.equal(code[left]+18,code[right])
                and torch.equal(scene[left],scene[right])):
            raise ValueError("Invalid same-channel redraws")
        j=torch.randperm(len(left),generator=gen).reshape(80,12)
        other=others[torch.randperm(len(others),generator=gen)].reshape(80,26)
        rows.append(indices[torch.cat((left[j],right[j],other),1)])
    order=torch.randperm(5,generator=gen)
    # Interleave receivers. Every half-batch belongs to a different RX from its partner.
    a,b=torch.stack(rows,1)[:,order].reshape(-1,2,50).unbind(1)
    out=torch.cat((a[:,:12],b[:,:12],a[:,12:24],b[:,12:24],a[:,24:],b[:,24:]),1)
    return out[torch.randperm(len(out),generator=gen)]


def objective(net,x,gains,exact,rx,paired):
    scores,_,local=net(x)
    wave,identity=gains.unbind(-1)
    target=.2*wave+.8*identity
    cost=(scores-target[None]).square().mean(2)
    cost=cost+.02*(local.sigmoid()-exact[None]).square().mean((2,3))
    mask=(torch.arange(FOLDS,device=x.device)[:,None]!=rx[None]).float()
    value=(mask*cost).sum(1)/mask.sum(1).clamp_min(1)
    if paired:
        diff=target[:24]-target[24:48]
        estimate=scores[:,:24]-scores[:,24:48]
        differences=(estimate-diff[None]).square().mean(2)
        # Stronger examples carry explicit ordering information.
        rank=torch.nn.functional.softplus(-diff.sign()[None]*estimate/.05)
        order=(rank*diff.abs().clamp_max(.5)[None]).mean(2)
        paired_mask=mask[:,:24]*mask[:,24:48]
        value=value+((.5*differences+.05*order)*paired_mask).sum(1)/paired_mask.sum(1).clamp_min(1)
    return value.sum()


class Recovery(Original):
    def __init__(self,key,n):
        nn.Module.__init__(self)
        self.key=key
        self.rich,_=design(key)
        self.base=CriticInverse("TC1",n)
        self.head=Motion(90 if self.rich else 26)
        self.register_buffer("profile",fields(n))

    def inputs(self,y,z):
        return features(y,z,self.rich)

    def allocate(self,key,scores):
        return weights(PRIOR[ARMS.index(key)],scores)
