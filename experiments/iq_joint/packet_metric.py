"""Calibrate a noise-conditional linear estimator in waveform and frozen feature metrics."""
import torch
from torch import nn
from torch.nn import functional as F
from cycle_posterior import CyclePosterior
from coherent_modes import CoherentModes
from wave_consistency import WaveConsistency
from coherent_consensus import phase_tie
from observable_run import Observable
from iq_inverse import delay
from panel import PACKET_METRIC_ARMS as ARMS


class MetricInverse(nn.Module):
    def __init__(self,key,n,components=None):
        super().__init__()
        if key not in ARMS:
            raise ValueError("Invalid metric reconstruction")
        self.use_teacher=key in ("PM1","PM3")
        self.expand=key in ("PM2","PM3")
        self.k=18 if self.expand else 3
        if components is None:
            components=(Observable("O7"),CyclePosterior("CP3",n),WaveConsistency("WC3",n),
                        CoherentModes("CM3",n))
        self.base,self.cycle,self.wave,self.modes=components
        self.register_buffer("coef",torch.zeros(3,self.k))

    def source_omissions(self):
        return ["raw","full","reference","cycle","wave","modes"]

    def represent(self,y,*,details=False):
        base=self.base(y)
        z,_,logits,estimate=self.cycle(y,aux=True)
        clean,_,shift=logits.softmax(1).split(1,1)
        terms=[]
        for signal in (z,self.wave(y),self.modes(y)):
            aligned,q=phase_tie(base,signal,shift)
            terms.append((1-clean)*q*(aligned-base))
        # Use three smooth noise regimes. All coefficients are estimated per source.
        x=(estimate[:,7:8]+1.2)/.55
        weights=torch.cat([-(x-c).square() for c in (0.,1.,2.)],1).softmax(1)
        result=base,torch.stack(terms,1),weights
        return (*result,logits,estimate) if details else result

    def design(self,terms):
        if not self.expand:
            return terms
        real=torch.cat((terms,delay(terms,-1),delay(terms,1)),1)
        return torch.cat((real,1j*real),1)

    @staticmethod
    def apply_coef(base,basis,coef):
        return base+(basis*coef[:,:,None]).sum(1)

    def forward(self,y,*,omit=""):
        a,terms,w=self.represent(y)
        if omit=="reference":
            return a
        if omit in ("cycle","wave","modes"):
            index=("cycle","wave","modes").index(omit)
            terms=terms.clone()
            terms[:,index]=0
        return self.apply_coef(a,self.design(terms),w@self.coef)


def waveform_system(basis,err):
    real=torch.view_as_real(basis).flatten(2)
    y=torch.view_as_real(err).flatten(1)
    n=err.size(1)
    # A packet with a large mismatch must not dominate the entire calibration.
    norm=(real[:,:3].square().sum((1,2))/(3*n)+.002)
    return (real@real.transpose(1,2))/(n*norm[:,None,None]),(real@y[:,:,None]).squeeze(-1)/(n*norm[:,None])


def sketch(net,basis,base,coef,teacher,h0,read,generator):
    # Differentiate only the current packet's coefficients. The reader is fixed.
    theta=coef.detach().requires_grad_(True)
    z=net.apply_coef(base,basis,theta)
    logits,h=read(z)
    delta=torch.cat(((logits/2).softmax(1)-(teacher/2).softmax(1),
                     F.normalize(h,dim=1)-F.normalize(h0,dim=1)),1)
    grad=[]
    values=[]
    for i in range(4):
        v=torch.randint(0,2,delta.shape,generator=generator,device=delta.device)*2-1
        val=(delta*v).sum(1)
        grad.append(torch.autograd.grad(val.sum(),theta,retain_graph=i<3)[0])
        values.append(val.detach())
    j=torch.stack(grad,1)
    r=torch.stack(values,1)
    jt=j.transpose(1,2)
    gram=jt@j/4.
    confidence=teacher.softmax(1).amax(1)
    # Normalize tightly concentrated derivatives while keeping weak signals weak.
    weight=confidence/(.1+gram.diagonal(dim1=-2,dim2=-1).sum(1))
    return gram*weight[:,None,None],-(jt@r[:,:,None]).squeeze(-1)*weight[:,None]/4.


def expand_system(h,b,w):
    outer=w[:,:,None]*w[:,None,:]
    return (torch.einsum("bij,bkl->ikjl",outer,h).reshape(3*h.size(1),-1),
            (w.T@b).flatten())


def fit(net,batches,reader,cache,seed):
    # Exact least squares in IQ, followed by two Gauss-Newton linearizations when enabled.
    gen=torch.Generator(device=net.coef.device).manual_seed(seed)
    k=net.coef.numel()
    records=[]
    for step in range(3 if net.use_teacher else 1):
        h=torch.zeros(k,k,device=net.coef.device,dtype=torch.float64)
        b=torch.zeros(k,device=h.device,dtype=h.dtype)
        n=0
        for a,terms,w,target,ids in batches:
            basis=net.design(terms)
            coef=w@net.coef
            current=net.apply_coef(a,basis,coef)
            gram,rhs=waveform_system(basis,target-current)
            if step:
                teacher,h0=(v.index_select(0,ids) for v in cache)
                g,r=sketch(net,basis,a,coef,teacher,h0,reader,gen)
                gram=gram+1.5*g
                rhs=rhs+1.5*r
            hh,bb=expand_system(gram,rhs,w)
            h+=hh.double()
            b+=bb.double()
            n+=len(a)
        reg=.003*n
        update=torch.linalg.solve(h+reg*torch.eye(k,device=h.device,dtype=h.dtype),
                                  b-reg*net.coef.double().flatten())
        if not torch.isfinite(update).all():
            raise FloatingPointError("Nonfinite coefficient system")
        net.coef.add_(update.reshape_as(net.coef).float(),alpha=.65 if step else 1.)
        records.append(dict(step=step+1,packets=n,norm=float(net.coef.norm()),max_abs=float(net.coef.abs().max())))
        print("SOLVED",records[-1],flush=True)
    return records
