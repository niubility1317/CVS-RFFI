"""Factorial continuation: additional measurement guidance and residual inversion."""
import torch
from torch import nn
from torch.nn import functional as F
from iq_inverse import Residual, iq, power, delay, gradient
from measurement import NativeMeasurement

RUN="20261215-phase1-iq-refine-wisig-lora-m8-r05"
ARMS=("S5","S6","S7","S8")
STEPS=4000
SEED=2026121521
LAGS=(0,-1,1,-3,3,-6,6)


def apply(x,h):
    return (torch.stack([delay(x,i) for i in LAGS],1)*h).sum(1)


def transpose(y,h):
    return sum(delay(v,-lag) for v,lag in zip((h.conj()*y[:,None]).unbind(1),LAGS))


class Refined(nn.Module):
    def __init__(self,arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.base=NativeMeasurement("S3")
        self.refine=arm in ("S7","S8")
        if self.refine:
            self.operator=nn.Sequential(nn.Conv1d(8,64,9,padding=4),
                Residual(64,1),Residual(64,3),Residual(64,9),Residual(64,27),
                nn.Conv1d(64,15,1))
            nn.init.zeros_(self.operator[-1].weight)
            nn.init.zeros_(self.operator[-1].bias)

    def forward(self,y,*,aux=False,omit=""):
        z,s,logits=self.base(y,aux=True,omit=omit)
        h=None
        if self.refine and omit!="inverse":
            a=logits.softmax(1)[:,1:] if logits is not None else y.real.new_zeros(len(y),1)
            b=s+a*(delay(s,-24)-s)
            mask=1-a*F.pad(torch.ones_like(s.real[:,-24:]),(s.size(1)-24,0))
            rms=power(y).mean(1,True).clamp_min(1e-12).sqrt()
            f=self.operator(torch.cat([iq(w/rms) for w in (b,z,b-z,gradient(z))],1))
            delta=.18*torch.complex(f[:,:7].tanh(),f[:,7:14].tanh())
            h=torch.cat([1+delta[:,:1],delta[:,1:]],1)
            precision=mask*(.1+.9*f[:,-1].sigmoid())
            # Minimize a weighted remeasurement residual about the common S3 estimate.
            # The final 24 missing samples remain under the prior when shifted.
            norm=h.abs().amax(-1).sum(1,True).square()
            prior=z
            for _ in range(3):
                g=transpose(precision*(apply(z,h)-b),h)+.3*(z-prior)
                z=z-g/(norm+.3)
        return (z,s,logits,h) if aux else z


def operator_loss(h,x,s,offset):
    target=torch.where(offset[:,None].bool(),x,s)
    right=torch.where(offset[:,None].bool(),delay(s,-24),s)
    valid=1.-offset[:,None]*F.pad(torch.ones_like(s.real[:,-24:]),(s.size(1)-24,0))
    return (power(apply(target,h)-right)*valid).sum()/valid.sum()
