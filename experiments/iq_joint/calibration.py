"""Phase-invariant local moments for a post-N5 correction. No reference in inference."""
import torch
from torch import nn

from iq_inverse import power
from many import RUN as ORIGINAL
from panel import CAL_ARMS as ARMS

RUN = "20261215-phase1-iq-calibration-wisig-lora-m8-r22"
SEED = 2026121591
WIDTH = 64
EPOCHS = 8
BATCH = 64


def inner(a,b):
    return (a.conj()*b).mean(-1)


def evidence(y,base,a,basis,width=WIDTH):
    y,base,a,basis = [t.reshape(len(t),-1,width) for t in (y,base,a,basis)]
    vectors = (y,base,a,basis)
    energies = [power(v).mean(-1)+1e-8 for v in vectors]
    norm = energies[0].mean(1,True)
    features = [(p/norm).log() for p in energies]
    for i,k in ((0,1),(1,2),(1,3),(2,3),(0,2),(0,3)):
        c = inner(vectors[i],vectors[k])/(energies[i]*energies[k]).sqrt()
        features.extend((c.real,c.imag))
    return torch.stack(features,1)


class Calibration(nn.Module):
    def __init__(self,arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.width = WIDTH
        self.layers = nn.Sequential(nn.Conv1d(16,48,1),nn.SiLU(),
            nn.Conv1d(48,48,3,padding=1),nn.SiLU(),
            nn.Conv1d(48,48,3,padding=2,dilation=2),nn.SiLU(),nn.Conv1d(48,4,1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self,features):
        r,i,u,v = (.5*self.layers(features).tanh()).unbind(1)
        if self.arm=="V1":
            u = r
        if self.arm in ("V1","V2"):
            i,v = torch.zeros_like(r),torch.zeros_like(u)
        return torch.complex(r,i),torch.complex(u,v)


def patch_stats(target,full,a,basis,y,s,width=WIDTH):
    r,a,basis,noise = [v.reshape(len(v),-1,width) for v in (target-full,a,basis,y-s)]
    aa,bb,rr,nn = [power(v).mean(-1) for v in (a,basis,r,noise)]
    c,u,v = inner(a,basis),inner(a,r),inner(basis,r)
    return torch.stack([aa,bb,rr,nn,c.real,c.imag,u.real,u.imag,v.real,v.imag],1)


def objective(arm,coeff,stats):
    a,beta = coeff
    aa,bb,rr,noise,cr,ci,ur,ui,vr,vi = stats.unbind(1)
    c,u,v = torch.complex(cr,ci),torch.complex(ur,ui),torch.complex(vr,vi)
    change = power(a)*aa + power(beta)*bb + 2*(a.conj()*beta*c).real
    err = rr + change - 2*(a.conj()*u+beta.conj()*v).real
    cost = err + .05*change
    if arm=="V4":
        cost = cost + .5*change*(rr/(rr+noise+1e-6))
    return (cost/(rr.mean(1,True)+1e-4)).mean()


def combine(full,a,basis,coeff,width=WIDTH):
    p,q = coeff
    return full + p.repeat_interleave(width,dim=1)*a + q.repeat_interleave(width,dim=1)*basis


class Calibrated(nn.Module):
    def __init__(self,backbone,head):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self,y,*,omit=""):
        if omit=="calibration":
            return self.backbone(y)
        if omit not in ("","full"):
            raise ValueError(omit)
        current,_,_,(base,first,second) = self.backbone.training_parts(y)
        a,basis = first-base,second-base
        width = self.head.width
        return combine(current,a,basis,self.head(evidence(y,base,a,basis,width)),width)
