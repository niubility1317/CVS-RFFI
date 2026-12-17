"""Energy-preserving reconstruction with a noise-whitened source subspace."""
import torch
from torch import nn
from iq_inverse import power,delay
from packet_metric import MetricInverse
from coherent_consensus import phase_tie
from panel import BAND_SPACE_ARMS as ARMS


RANK=4
WIDTH=96


def spectral(x):
    return torch.fft.fft(x.reshape(*x.shape[:-1],-1,256),norm="ortho").reshape(*x.shape[:-1],-1,16,16)


def waveform(x):
    return torch.fft.ifft(x.reshape(x.shape[0],-1,256),norm="ortho").flatten(1)


def norm(x):
    return power(x).sum(-1,True).clamp_min(1.e-16).sqrt()


def dot(x,y):
    return (x.real*y.real+x.imag*y.imag).sum(-1,True)


def tangent(x,u):
    return x-u*dot(x,u)


def project(x,basis):
    coeff=(x.unsqueeze(-1)*basis.conj()).sum(-2,True)
    return (basis*coeff).sum(-1)


def shared_plane(x,u,basis):
    pu=project(u,basis)
    px=project(x,basis)
    return px-pu*(dot(px,pu)/dot(pu,pu).clamp_min(1.e-12))


def source_cov(v):
    # Sum of outer products. No centering across devices or across datasets.
    y=spectral(v).movedim(0,-2).cdouble()
    return y.transpose(-2,-1)@y.conj()


def basis_from_cov(clean,noise):
    eye=torch.eye(16,device=noise.device,dtype=noise.dtype)
    s=noise.diagonal(dim1=-2,dim2=-1).real.mean(-1,True).unsqueeze(-1).clamp_min(1.e-10)
    w,v=torch.linalg.eigh(noise/s+.05*eye)
    h=v*w.clamp_min(1.e-6).rsqrt().unsqueeze(-2)
    white=h@v.mH
    unwhite=(v*w.clamp_min(1.e-6).sqrt().unsqueeze(-2))@v.mH
    _,b=torch.linalg.eigh(white@clean@white.mH)
    return torch.linalg.qr(unwhite@b[..., -RANK:],mode="reduced").Q.cfloat()


def make_bases(cov):
    if cov.shape[:2]!=(5,2):
        raise ValueError("Expected five independent source receiver moments")
    # Accumulate only included receivers, never subtract a held total.
    return torch.stack([basis_from_cov(*cov[[j for j in range(5) if j!=i]].sum(0).unbind(0))
                        for i in range(6)])


def describe(y,prior):
    anchor,terms,w,logits,_=prior.represent(y,details=True)
    z=prior.apply_coef(anchor,terms,w@prior.coef)
    clean,_,shift=logits.softmax(1).split(1,1)
    raw=y+shift*(delay(y,-24)-y)
    residual=phase_tie(z,raw,shift)[0]-z
    return torch.cat((z[:,None],terms,residual[:,None]),1),clean


class Block(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.body=nn.Sequential(nn.GroupNorm(8,WIDTH),nn.SiLU(),
                nn.Conv2d(WIDTH,WIDTH,3,padding=(1,d),dilation=(1,d),groups=WIDTH),
                nn.Conv2d(WIDTH,2*WIDTH,1),nn.GLU(1))

    def forward(self,x):
        return x+self.body(x)


class BandSolver(nn.Module):
    def __init__(self,key):
        super().__init__()
        if key not in ARMS:
            raise ValueError("Unknown band estimator")
        self.mode=("shared","individual","joint","free","joint")[ARMS.index(key)//2]
        self.body=nn.Sequential(nn.Conv2d(198,WIDTH,1),*[Block(i) for i in (1,2,4,1)])
        self.read=nn.Conv2d(WIDTH,51,1)
        nn.init.normal_(self.read.weight,std=.002)
        nn.init.zeros_(self.read.bias)

    def forward(self,desc,clean,basis,omit="",aux=False):
        z=desc[:,0]
        p=spectral(z)
        r=norm(p)
        u=p/r
        pu=project(u,basis)
        waves=desc[:,1:]
        diff=spectral(waves)
        scale=norm(diff).clamp_min(.0001)
        unit=diff/scale
        left=unit.transpose(1,2).transpose(2,3).flatten(-2)
        # The same measurements drive every architecture. Output spaces differ.
        state=torch.cat((u,pu,left),-1)
        ctx=torch.cat((r.log().clamp(-12,8),dot(pu,pu),
                       scale.squeeze(-1).permute(0,2,3,1).log()),-1)
        x=torch.cat((state.real,state.imag,ctx),-1)
        pred=self.read(self.body(x.permute(0,3,1,2).contiguous())).permute(0,2,3,1)
        direct=torch.complex(pred[...,:16],pred[...,16:32])
        common=shared_plane(direct,u,basis)
        # Four registered residuals, their quadratures and one-sample neighbors.
        neighbors=[]
        for lag in (-1,1):
            v=spectral(delay(waves,lag))
            neighbors.append(v/norm(v).clamp_min(.0001))
        cols=torch.cat((unit,1j*unit,*neighbors),1)
        local=(cols*pred[...,32:48].permute(0,3,1,2).unsqueeze(-1)).sum(1)
        local=tangent(local,u)
        if self.mode=="joint":
            local=local-shared_plane(local,u,basis)
        if self.mode=="individual" or omit=="shared":
            common=torch.zeros_like(common)
        if self.mode=="shared" or omit=="individual":
            local=torch.zeros_like(local)
        noise,uncertainty,harm=pred[...,48:].unbind(-1)
        # Smoothly bound the angular change and retain the exact spectral energy.
        rate=(1-clean)[:,:,None,None]*(1.-.65*harm.sigmoid().unsqueeze(-1))
        d=(common+local)*rate
        direction=(u+d)/norm(u+d)
        out=waveform(direction*r)
        if aux:
            return out,direction,u,noise,uncertainty,harm,common,local
        return out


class BandInverse(nn.Module):
    def __init__(self,key,n,prior=None):
        super().__init__()
        self.prior=MetricInverse("PM0",n) if prior is None else prior
        self.prior.eval().requires_grad_(False)
        self.solver=BandSolver(key)
        self.register_buffer("basis",torch.zeros(n//256,16,16,RANK,dtype=torch.complex64))

    def source_omissions(self):
        parts=["raw","full","reference"]
        return parts+(["shared","individual"] if self.solver.mode in ("joint","free") else [])

    def forward(self,y,*,omit=""):
        x,c=describe(y,self.prior)
        if omit=="reference":
            return x[:,0]
        return self.solver(x,c,self.basis,omit)
