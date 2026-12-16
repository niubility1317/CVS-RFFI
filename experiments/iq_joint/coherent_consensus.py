"""Combine distinct inverse estimates in the same observation phase and frequency frame."""
import torch
from iq_inverse import power
from torch import nn
from panel import CONSENSUS_ARMS as ARMS
from observable_run import Observable
from cycle_posterior import CyclePosterior
from wave_consistency import WaveConsistency


def phase_tie(reference,other,shift,*,drift=True):
    # A frequency offset gives a phase ramp, not a different burst shape.
    c=reference*other.conj()
    local=c.reshape(len(c),-1,64).mean(2)
    offset=(local[:,1:]*local[:,:-1].conj()).mean(1,True)
    hz=torch.atan2(offset.imag,offset.real+1.e-7)/64.
    if drift:
        hz=hz*(1-shift)
    else:
        hz=torch.zeros_like(hz)
    angle=hz*torch.arange(c.size(1),device=c.device)
    rotation=torch.complex(angle.cos(),angle.sin())
    alpha=(c*rotation.conj()).sum(1,True)/power(other).sum(1,True).clamp_min(1.e-6)
    aligned=other*rotation*alpha
    coherence=power(aligned).mean(1,True)/power(reference).mean(1,True).clamp_min(1.e-7)
    return aligned,coherence.clamp(0,1)


def interpolate(a,b,c,logits,mode):
    clean,_,shift=logits.softmax(1).split(1,1)
    b0,weight=phase_tie(a,b,shift,drift=mode!="scalar")
    delta=weight*(b0-a)
    if mode=="raw":
        return (a+b+c)/3
    if mode=="scalar":
        return a+(1-clean)*delta*.5
    if mode=="ramp":
        return a+(1-clean)*delta*.5
    c0,w=phase_tie(a,c,shift)
    if mode=="three":
        return a+(1-clean)*(delta+w*(c0-a))/3
    if mode=="pair":
        return a+(1-clean)*w*(c0-a)*.5
    if mode=="coupled":
        # Find a common IQ estimate by minimizing a smooth robust objective per 16 points.
        obs=torch.stack([a,b0,c0],1)
        trust=torch.stack([torch.ones_like(weight),weight,w],1)
        z=a
        for _ in range(3):
            var=power(obs-z[:,None]).reshape(len(a),3,-1,16).mean(-1)
            noise=var.mean(1,True)
            precision=trust/torch.sqrt(var+.35*noise+.0003)
            weights=precision/precision.sum(1,True)
            z=(obs*weights.repeat_interleave(16,dim=-1)).sum(1)
        return a+(1-clean)*(z-a)
    raise ValueError("Unknown coordinate estimator")

METHODS=("scalar","ramp","three","coupled")


class Consensus(nn.Module):
    def __init__(self,key,n,components=None):
        super().__init__()
        if key not in ARMS:
            raise ValueError("Unknown consensus method")
        self.method=METHODS[ARMS.index(key)]
        triple=self.method in ("three","coupled")
        if components is None:
            components=(Observable("O7"),CyclePosterior("CP3",n),WaveConsistency("WC3",n) if triple else None)
        self.obs,self.posterior,self.measure=components
        if triple!=(self.measure is not None):
            raise ValueError("Incomplete branch set")

    def source_omissions(self):
        return ["raw","full","reference"]

    def forward(self,y,*,omit=""):
        a=self.obs(y)
        if omit=="reference":
            return a
        b,_,logits,_=self.posterior(y,aux=True)
        c=self.measure(y) if self.measure is not None else None
        return interpolate(a,b,c,logits,self.method)
