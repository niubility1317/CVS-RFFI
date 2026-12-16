"""Separate nonrepeating detail from coherent cycles in a predicted carrier frame."""
import torch
from torch import nn
from torch.nn import functional as F

from cycle_posterior import PERIOD
from iq_inverse import power, delay
from packet_metric import MetricInverse
from panel import PERIOD_DETAIL_ARMS as ARMS


class CycleFrame(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.n=n
        self.p=PERIOD[n]
        self.length=n-(24 if n==256 else 0)
        self.pad=(-n)%self.p
        ix=torch.arange(n+self.pad)
        self.register_buffer("cycle",(ix//self.p).float())
        self.register_buffer("valid",(ix<self.length).float().view(1,-1,self.p))
        self.register_buffer("support",(ix<n).float().view(1,-1,self.p))

    def rotation(self,z):
        a=z[:,:self.length]
        c=(a[:,self.p:]*a[:,:-self.p].conj()).sum(1,True)
        angle=torch.atan2(c.imag,c.real)
        t=angle*self.cycle
        return torch.complex(t.cos(),t.sin()).view(len(z),-1,self.p)

    def grid(self,z,rotation):
        return F.pad(z,(0,self.pad)).reshape(len(z),-1,self.p)*rotation.conj()

    def waveform(self,grid,rotation):
        return (grid*rotation).flatten(1)[:,:self.n]

    def common(self,grid):
        return (grid*self.valid).sum(1,True)/self.valid.sum(1,True)

    def detail(self,grid):
        return (grid-self.common(grid))*self.valid


class AxialBlock(nn.Module):
    def __init__(self,width,d):
        super().__init__()
        self.update=nn.Sequential(
            nn.GroupNorm(6,width),nn.SiLU(),
            nn.Conv2d(width,width,(1,5),padding=(0,2*d),dilation=(1,d),groups=width),
            nn.Conv2d(width,width,(3,1),padding=(1,0),groups=width),
            nn.Conv2d(width,2*width,1),nn.GLU(1))

    def forward(self,h):
        return h+self.update(h)


def channels(*grids):
    return torch.stack([part for w in grids for part in (w.real,w.imag)],1)


def iq2(x):
    return torch.complex(x[:,0],x[:,1])


class DetailInverse(nn.Module):
    def __init__(self,key,n,prior=None):
        super().__init__()
        if key not in ARMS:
            raise ValueError("Unexpected period experiment")
        self.key=key
        self.prior=MetricInverse("PM0",n) if prior is None else prior
        self.prior.eval().requires_grad_(False)
        self.frame=CycleFrame(n)
        c=48
        self.encoder=nn.Sequential(nn.Conv2d(15,c,1),*[AxialBlock(c,d) for d in (1,2,4)])
        self.thermal=nn.Conv2d(c,2,1)
        self.channel=nn.Sequential(nn.Conv2d(c+2,c,1),*[AxialBlock(c,d) for d in (4,2,1)],nn.Conv2d(c,2,1))
        for last in (self.thermal,self.channel[-1]):
            nn.init.normal_(last.weight,std=.003)
            nn.init.zeros_(last.bias)

    def source_omissions(self):
        return ["raw","full","reference","without_channel"]

    def forward(self,y,*,aux=False,omit=""):
        f=self.frame
        anchor,terms,w,logits,_=self.prior.represent(y,details=True)
        z=self.prior.apply_coef(anchor,terms,w@self.prior.coef)
        if omit=="reference":
            return z
        clean,_,shift=logits.softmax(1).split(1,1)
        aligned=(1.-shift)*y+shift*delay(y,-24)
        gain=(z*aligned.conj()).sum(1,True)/power(aligned).sum(1,True).clamp_min(1.e-6)
        rot=f.rotation(z)
        a=f.grid(z,rot)
        u=f.grid(gain*aligned-z,rot)
        scale=(power(u).mean((1,2),True)+.0004).sqrt().clamp_max(.45)
        innovation=u/scale
        inputs=channels(a,f.detail(a),innovation,f.detail(innovation),f.grid(z-anchor,rot)/scale,
                        f.common(a).expand_as(a))
        mask=f.valid.expand_as(a.real)
        extra=torch.stack((mask,f.support.expand_as(mask),scale.log().expand_as(mask)),1)
        h=self.encoder(torch.cat((inputs,extra),1))
        # Observation minus the predicted noise, followed by multipath compensation.
        denoised=iq2(self.thermal(h))
        distortion=iq2(self.channel(torch.cat((h,channels(denoised)),1)))
        def restrict(x):
            return x*f.support if self.key=="PD0" else f.detail(x)
        ds=restrict(denoised)*scale
        dh=restrict(distortion)*scale
        if omit=="without_channel":
            dh=torch.zeros_like(dh)
        result=z+(1.-clean)*f.waveform(ds-dh,rot)
        if aux:
            return result,z,rot,gain,shift,scale,ds,dh
        return result
