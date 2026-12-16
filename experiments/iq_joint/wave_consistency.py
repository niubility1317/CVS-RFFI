"""Map a burst back through a learned measurement and regularize its cycle innovations."""
import torch
from torch import nn
from torch.nn import functional as F
from cycle_posterior import PERIOD,subspace
from iq_inverse import iq, power, delay, gradient, Residual
from measurement import Spectrum
from panel import WAVE_CONSISTENCY_ARMS as ARMS


def propagate(x,op):
    response,main,image,mask=op
    v=main*torch.fft.ifft(response*torch.fft.fft(x))
    return mask*(v+image*v.conj())


def transpose(y,op):
    response,main,image,mask=op
    q=mask*y
    q=main.conj()*(q+image*q.conj())
    return torch.fft.ifft(response.conj()*torch.fft.fft(q))


def inner(x,y):
    return (x*y.conj()).real.mean(1,True)


def solve(prior,obs,op,strength):
    # Two real CG iterations on I + A* W A. All quantities come from the current burst.
    est=prior
    r=transpose(strength*(obs-propagate(est,op)),op)
    d=r
    norm=inner(r,r)
    for _ in range(2):
        q=d+transpose(strength*propagate(d,op),op)
        a=norm/inner(q,d).clamp_min(1.e-12)
        est=est+a*d
        r=r-a*q
        nxt=inner(r,r)
        d=r+(nxt/norm.clamp_min(1.e-12))*d
        norm=nxt
    return est


def coherent(x,p):
    # Leave-one-cycle-out complex LS consensus. Exclude the incomplete end as a donor.
    n=int(x.size(1))
    v=F.pad(x,(0,(-n)%p)).reshape(len(x),-1,p)
    k=v.size(1)
    corr=v@v.conj().transpose(1,2)/p
    energy=corr.diagonal(dim1=1,dim2=2).real.clamp_min(1.e-5)
    rho=power(corr)/(energy[:,None]*energy[:,:,None])
    valid=~torch.eye(k,device=x.device,dtype=torch.bool)
    if n%p:
        valid[:,-1]=False
    weight=valid*rho.clamp(0,1).square()
    matched=(weight*corr/energy[:,None])@v
    return ((matched+.05*v)/(.05+weight.sum(-1,True))).reshape(len(x),-1)[:,:n]


class WavePrior(nn.Module):
    def __init__(self):
        super().__init__()
        self.entry=nn.Sequential(nn.Conv1d(16,96,8,4,2),Residual(96,1),Residual(96,4))
        self.deep=nn.Sequential(nn.Conv1d(96,192,8,4,2),
            *[Residual(192,d) for d in (1,2,4,8,16,4)],nn.ConvTranspose1d(192,96,8,4,2))
        self.head=nn.Sequential(Residual(96,2),nn.Conv1d(96,16,1))
        nn.init.normal_(self.head[-1].weight,std=.003)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self,obs,start,current,grad,reference,unit):
        scale=power(grad).mean(1,True).add(.0001).sqrt()
        u=torch.cat([iq(v) for v in (obs,start,current,grad/scale,reference,
                        current-reference,gradient(current),current*unit.conj())],1)
        z=self.entry(u)
        parts=self.head(z+self.deep(z)).reshape(len(z),4,4,-1).transpose(2,3).flatten(2).tanh()
        a,b=torch.complex(parts[:,::2],parts[:,1::2]).unbind(1)
        return current+.42*a+.55*b*(reference-current)


class WaveConsistency(nn.Module):
    def __init__(self,key,n):
        super().__init__()
        if key not in ARMS or n not in PERIOD:
            raise ValueError("Invalid waveform model")
        self.n,self.p=n,PERIOD[n]
        self.detail=key in ("WC2","WC3")
        self.consistency=key in ("WC1","WC3")
        self.register_buffer("unit",torch.ones(1,n,dtype=torch.complex64))
        self.native=Spectrum()
        self.baseband=Spectrum()
        self.front=nn.Sequential(nn.Conv1d(12,96,8,4,2),
            *[Residual(96,d) for d in (1,2,4,8,16,32)])
        self.global_head=nn.Sequential(nn.AdaptiveAvgPool1d(8),nn.Flatten(),
                                       nn.Linear(96*8,192),nn.SiLU(),nn.Linear(192,37))
        self.profile=nn.Conv1d(96,6,1)
        self.priors=nn.ModuleList([WavePrior(),WavePrior()])
        nn.init.normal_(self.global_head[-1].weight,std=.002)
        nn.init.zeros_(self.global_head[-1].bias)
        nn.init.zeros_(self.profile.weight)
        nn.init.zeros_(self.profile.bias)

    @torch.no_grad()
    def prepare(self,bank,seed):
        basis,_=subspace(bank,seed)
        v=basis[0:1]
        unit=v/v.abs().clamp_min(1.e-8)
        if not unit.isfinite().all() or unit.size(1)!=self.n:
            raise ValueError("Wrong source reference")
        self.unit.copy_(unit)

    def valid_gradient(self):
        return self.global_head[-1].weight.grad.norm()>0 and self.priors[-1].head[-1].weight.grad.norm()>0

    def source_omissions(self):
        return ["raw","full","time","spectrum","priors"]+(
            ["solve"] if self.consistency else [])+(["cycle"] if self.detail else [])

    def forward(self,wave,*,aux=False,omit=""):
        if not wave.is_complex() or wave.ndim!=2 or wave.shape[1]!=self.n:
            raise ValueError("Expected a native IQ packet")
        scale=power(wave).mean(1,True).clamp_min(1.e-10).sqrt()
        y=wave/scale
        ahead=delay(y,-24)
        v=self.front(torch.cat([iq(z) for z in (y,ahead,gradient(y),y*self.unit.conj(),
                        ahead*self.unit.conj(),y*delay(y,self.p).conj())],1))
        g=self.global_head(v)
        logits=g[:,:3]
        clean,_,shift=logits.softmax(1).split(1,1)
        if omit=="time":
            shift=torch.zeros_like(shift)
        obs=y+shift*(ahead-y)
        mask=1-shift*(torch.arange(self.n,device=y.device)>=self.n-24).float()
        fields=F.interpolate(self.profile(v),size=self.n,mode="linear",align_corners=False)
        pred=fields[:,:2]
        signal,noise=pred.unbind(1)
        # In the already aligned coordinate estimate the noise-free received signal.
        # Otherwise fit a forward operator from ground coordinates to measured samples.
        taps=torch.complex(g[:,3:20].tanh(),g[:,20:37].tanh())*.2
        kernel=F.pad(taps,(0,self.n-17)).roll(-2,dims=1)
        response=1+shift*torch.fft.fft(kernel)
        a,b=torch.complex(fields[:,2::2].tanh(),fields[:,3::2].tanh()).unbind(1)
        op=(response,1+shift*.95*a,shift*.15*b,mask)
        strength=(.035*torch.exp((signal-noise).clamp(-1,7))).clamp(.03,3.)
        estimate=obs
        if omit!="spectrum":
            first=self.native(obs,64)
            unit=self.unit if self.detail else torch.ones_like(self.unit)
            second=self.baseband(obs*unit.conj(),256)*unit
            estimate=obs+.5*(first+second)
        start=estimate
        ref=coherent(estimate,self.p) if self.detail and omit!="cycle" else estimate
        proposals=[]
        for prior in self.priors:
            if omit!="priors":
                grad=transpose(obs-propagate(estimate,op),op) if self.consistency else obs-estimate
                estimate=prior(obs,start,estimate,grad,ref,self.unit)
            if self.consistency and omit!="solve":
                estimate=solve(estimate,obs,op,strength)
            proposals.append(estimate*scale)
        result=clean*wave+(1-clean)*estimate*scale
        if aux:
            return result,start*scale,logits,pred,op,proposals
        return result
