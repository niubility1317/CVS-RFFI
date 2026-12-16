"""Reconstruct orthogonal clean variations and a phase anchored to the real observation."""
import torch
from torch import nn
from torch.nn import functional as F
from cycle_posterior import CyclePosterior,RANK
from iq_inverse import delay,power
from panel import COHERENT_MODES_ARMS as ARMS


def unit(z):
    radius=z.abs()
    return torch.where(radius>1.e-6,z/radius.clamp_min(1.e-6),torch.ones_like(z))


class ModeLayer(nn.Module):
    def __init__(self,c=128):
        super().__init__()
        self.project=nn.Sequential(nn.LayerNorm(c),nn.Linear(c,c*3))
        self.end=nn.Linear(c,c)
        self.mlp=nn.Sequential(nn.LayerNorm(c),nn.Linear(c,3*c),nn.GELU(),nn.Linear(3*c,c))

    def forward(self,z):
        q,k,v=self.project(z).reshape(len(z),RANK,3,4,-1).permute(2,0,3,1,4).unbind(0)
        attended=F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape_as(z)
        z=z+self.end(attended)
        return z+self.mlp(z)


class CoherentModes(CyclePosterior):
    def __init__(self,key,n):
        if key not in ARMS:
            raise ValueError("Invalid mode model")
        # New random weights. The cycle encoder supplies the time representation.
        super().__init__("CP3",n)
        self.key=key
        self.anchor=key!="CM1"
        self.modes=key!="CM0"
        if self.modes:
            self.index=nn.Parameter(torch.randn(1,RANK,128)*.03)
            self.map_modes=nn.Linear(13,128)
            self.transform=nn.Sequential(*[ModeLayer() for _ in range(4)],nn.LayerNorm(128),nn.Linear(128,2))
            nn.init.zeros_(self.transform[-1].weight)
            nn.init.zeros_(self.transform[-1].bias)
        if self.anchor:
            self.angle=nn.Sequential(nn.Linear(12,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,1))
            nn.init.zeros_(self.angle[-1].weight)
            nn.init.zeros_(self.angle[-1].bias)

    def valid_gradient(self):
        return (super().valid_gradient() and (not self.modes or self.transform[-1].weight.grad.norm()>0)
                and (not self.anchor or self.angle[-1].weight.grad.norm()>0))

    def source_omissions(self):
        return super().source_omissions()+(["anchor"] if self.anchor else [])+(["modes"] if self.modes else [])

    def whiten(self,x):
        # A fixed amplitude floor caps the amplification of near-null directions.
        return (x@self.basis.conj().T)/(self.eigen+.002).sqrt()

    def forward(self,wave,*,aux=False,omit=""):
        z,rx,logits,state=super().forward(wave,aux=True,omit=omit)
        clean,_,shift=logits.softmax(1).split(1,1)
        obs=wave+shift*(delay(wave,-24)-wave)
        valid=1-shift*(torch.arange(self.n,device=z.device)>=self.n-24).float()
        corr=(obs*z.conj()*valid).mean(1,True)
        denominator=(power(obs).mean(1,True)*power(valid*z).mean(1,True)).clamp_min(1.e-8).sqrt()
        normalized=corr/denominator
        if self.modes and omit!="modes":
            # Predict residuals jointly in the 64 empirical clean coordinates, not 64 sample bins.
            coeff=self.whiten(z)
            phase=unit(coeff[:,:1]).detach()
            inputs=[coeff/phase,self.whiten(obs)/phase,self.whiten(rx)/phase]
            pairs=torch.view_as_real(torch.stack(inputs,-1)).flatten(-2).clamp(-8,8)
            energy=(self.eigen+.002).log()/6.
            shared=torch.cat((state[:,4:],shift,normalized.abs()),1)
            factors=torch.cat((pairs,energy[None,:,None].expand(len(z),-1,1),
                               shared[:,None].expand(-1,RANK,-1)),2)
            delta=self.transform(self.map_modes(factors)+self.index).tanh()
            step=torch.complex(delta[:,:,0],delta[:,:,1])*(self.eigen+.002).sqrt()
            z=z+.32*(1-clean)*phase*(step@self.basis)
        if self.anchor and omit!="anchor":
            # Use a single common phase only. No target waveform enters this estimate.
            turn=unit((obs*z.conj()*valid).mean(1,True))
            u=torch.cat((state,shift,normalized.real,normalized.imag,normalized.abs()),1)
            correction=1.5*self.angle(u).tanh()
            rot=turn*torch.complex(correction.cos(),correction.sin())
            # A packet already cropped to remove numerical latency has no absolute phase target.
            z=z*unit((1-shift)+shift*rot)
        return (z,rx,logits,state) if aux else z
