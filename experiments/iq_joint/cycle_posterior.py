"""A standalone burst inverse model with a source covariance and a measured channel."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from iq_inverse import iq, power, delay, gradient, Residual
from panel import CYCLE_POSTERIOR_ARMS as ARMS

RANK=64
PERIOD={256:20,8192:1024}


def subspace(bank,seed,count=1024):
    # No test or held packets in this bank. Projector fits IQ, never identities.
    ids=np.random.default_rng(seed).choice(len(bank),count,replace=False)
    values=np.ascontiguousarray(bank[np.sort(ids),0])
    if values.dtype!=np.complex64 or values.shape[1] not in PERIOD:
        raise ValueError("Wrong source waveform type")
    x=torch.frombuffer(bytearray(values.tobytes()),dtype=torch.complex64).reshape(values.shape).to(torch.complex128)
    x=x/power(x).mean(1,True).clamp_min(1.e-9).sqrt()
    energy,u=torch.linalg.eigh(x@x.mH/count)
    values=energy[-RANK:].flip(0).clamp_min(1.e-10)
    basis=(u[:,-RANK:].flip(1).mH@x)/(count*values[:,None]).sqrt()
    return basis.cfloat(),values.float()


def targets(trace):
    # Unknown overall phase is a nuisance. Learn relative paths, never a TX ID.
    h=torch.complex(trace[...,:3],trace[...,3:6])
    main=h[...,0:1]
    energy=power(main).mean(1)
    ratio=(h[...,1:]*main.conj()).mean(1)/(energy+.01)
    weight=power(h[...,1:])
    tau=(trace[...,7:9]*weight).sum(1)/weight.sum(1).clamp_min(1.e-8)
    return torch.cat((torch.view_as_real(ratio).flatten(1).clamp(-1,1),
                      tau.log1p()/3.,trace[...,11:13].mean(1).clamp_min(1.e-6).log()/6.),1)


def invert(observed,estimate):
    # Relative three-path response. Frequency in cycles/sample, fractional delays in samples.
    g=torch.complex(estimate[:,:4:2],estimate[:,1:4:2])
    tau=torch.expm1((3*estimate[:,4:6]).clamp(0,3.))
    f=torch.fft.fftfreq(observed.size(1),device=observed.device)
    angle=(-2*math.pi)*tau[:,:,None]*f
    response=1+(g[:,:,None]*torch.complex(angle.cos(),angle.sin())).sum(1)
    ridge=(6*(estimate[:,7:8]-estimate[:,6:7])).exp().clamp(.02,2.)
    filt=(1+ridge)*response.conj()/(power(response)+ridge)
    return torch.fft.ifft(torch.fft.fft(observed)*filt)


def carrier(y,pilot):
    # Pilot removed, a local phase increment remains. Its absolute starting phase is retained.
    u=(y*pilot.conj()).reshape(len(y),-1,64).mean(2)
    cross=(u[:,1:]*u[:,:-1].conj()).mean(1,True)
    omega=torch.atan2(cross.imag,cross.real+1.e-6)/64.
    pos=torch.arange(y.size(1),device=y.device)
    angle=omega*pos
    return torch.complex(angle.cos(),angle.sin())


class Axial(nn.Module):
    """Attention across homologous positions of different cycles and across pooled phases."""
    def __init__(self,width,across):
        super().__init__()
        self.across=across
        self.local=nn.Sequential(nn.GroupNorm(8,width),nn.Conv2d(width,width,(3,5),padding=(1,2),groups=8),
                                 nn.SiLU(),nn.Conv2d(width,width,1))
        self.norm=nn.GroupNorm(8,width)
        self.qkv=nn.Linear(width,3*width)
        self.project=nn.Linear(width,width)
        self.mlp=nn.Sequential(nn.GroupNorm(8,width),nn.Conv2d(width,2*width,1),
                               nn.GELU(),nn.Conv2d(2*width,width,1))

    def forward(self,h):
        h=h+self.local(h)
        b,c,r,p=h.shape
        z=self.norm(h)
        if self.across:
            seq=z.permute(0,3,2,1).reshape(b*p,r,c)
        else:
            # Limit within-cycle attention cost without shortening the waveform.
            length=min(int(p),32)
            seq=F.adaptive_avg_pool2d(z,(r,length)).permute(0,2,3,1).reshape(b*r,length,c)
        q,k,v=self.qkv(seq).reshape(len(seq),seq.size(1),3,4,c//4).permute(2,0,3,1,4).unbind(0)
        mixed=F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape_as(seq)
        mixed=self.project(mixed)
        if self.across:
            h=h+mixed.reshape(b,p,r,c).permute(0,3,2,1)
        else:
            h=h+F.interpolate(mixed.reshape(b,r,length,c).permute(0,3,1,2),
                              size=(r,p),mode="bilinear",align_corners=False)
        return h+self.mlp(h)


class CyclePosterior(nn.Module):
    def __init__(self,key,n):
        super().__init__()
        if key not in ARMS or n not in PERIOD:
            raise ValueError("Unknown cycle posterior configuration")
        self.key,self.n,self.period=key,n,PERIOD[n]
        self.use_channel=key in ("CP1","CP3")
        self.use_basis=key in ("CP2","CP3")
        self.register_buffer("basis",torch.zeros(RANK,n,dtype=torch.complex64))
        self.register_buffer("eigen",torch.ones(RANK))
        self.front=nn.Sequential(nn.Conv1d(12,64,8,4,2),*[Residual(64,d) for d in (1,2,4,8,16)])
        self.timing=nn.Sequential(nn.AdaptiveAvgPool1d(8),nn.Flatten(),nn.Linear(512,128),
                                  nn.SiLU(),nn.Linear(128,3))
        self.channel=nn.Sequential(nn.AdaptiveAvgPool1d(8),nn.Flatten(),nn.Linear(512,192),
                                   nn.SiLU(),nn.Linear(192,8))
        # Start from a flat response and positive log-delay coordinates.
        nn.init.zeros_(self.channel[-1].weight)
        with torch.no_grad():
            self.channel[-1].bias.copy_(torch.tensor([0.,0.,0.,0.,.28,.48,0.,-.85]))
        width=128
        self.encoder=nn.Conv2d(20*4,width,1)
        self.layers=nn.ModuleList([Axial(width,i%2==0) for i in range(6)])
        self.decode=nn.Sequential(nn.GroupNorm(8,width),nn.SiLU(),nn.Conv2d(width,10*4,1))
        nn.init.normal_(self.decode[-1].weight,std=.002)
        nn.init.zeros_(self.decode[-1].bias)

    @torch.no_grad()
    def prepare(self,bank,seed):
        basis,eigen=subspace(bank,seed)
        if basis.shape!=self.basis.shape or not torch.isfinite(basis).all():
            raise ValueError("Invalid clean basis")
        self.basis.copy_(basis)
        self.eigen.copy_(eigen)

    def valid_gradient(self):
        return self.channel[-1].weight.grad.norm()>0 and self.decode[-1].weight.grad.norm()>0

    def source_omissions(self):
        return ["raw","full","time","cycle","phase"]+(
            ["inverse"] if self.use_channel else [])+(["subspace"] if self.use_basis else [])

    def forward(self,wave,*,aux=False,omit=""):
        if wave.ndim!=2 or wave.shape[1]!=self.n or not wave.is_complex():
            raise ValueError("Wrong native packet")
        b,n=wave.shape
        scale=power(wave).mean(1,True).clamp_min(1.e-9).sqrt()
        y=wave/scale
        pilot=self.basis[0:1]*math.sqrt(self.n)
        ahead=delay(y,-24)
        context=torch.cat([iq(v) for v in (y,ahead,gradient(y),y*pilot.conj(),
                                           ahead*pilot.conj(),y*delay(y,self.period).conj())],1)
        encoded=self.front(context)
        logits=self.timing(encoded)
        state=self.channel(encoded)
        clean,_,shift=logits.softmax(1).split(1,1)
        if omit=="time":
            shift=torch.zeros_like(shift)
        aligned=y+shift*(ahead-y)
        ramp=carrier(aligned.detach(),pilot)
        stable=aligned*ramp.conj()
        calibrated=invert(stable,state) if self.use_channel and omit!="inverse" else stable
        if self.use_basis and omit!="subspace":
            coeff=calibrated@self.basis.conj().T
            noise=(state[:,7:8]*6).exp().clamp(1.e-6,2.)
            shrink=self.eigen/(self.eigen+noise)
            posterior=(coeff*shrink)@self.basis
        else:
            posterior=calibrated
        # The pilot fixes the local complex coordinate, never the predicted identity.
        phase=(calibrated*pilot.conj()).mean(1,True)
        phase=phase/power(phase).clamp_min(1.e-6).sqrt()
        unit=phase*pilot
        repeat=delay(calibrated,self.period)
        signals=(aligned,stable,calibrated,posterior,calibrated-posterior,
                 calibrated*unit.conj(),gradient(calibrated),unit,repeat,calibrated*repeat.conj())
        feats=torch.cat([iq(v) for v in signals],1)
        pad=(-self.n)%self.period
        p=self.period//4
        z=F.pad(feats,(0,pad)).reshape(b,20,-1,p,4).permute(0,1,4,2,3).flatten(1,2)
        z=self.encoder(z)
        for layer in self.layers:
            if omit!=("cycle" if layer.across else "phase"):
                z=layer(z)
        head=self.decode(z).reshape(b,10,4,-1,p).permute(0,1,3,4,2).flatten(2)[:,:,:self.n]
        m=torch.complex(head[:,::2].tanh(),head[:,1::2].tanh())
        # One samplewise posterior reconstruction. No choice between pretrained restorers.
        center=calibrated+.5*(1+m[:,0])*(posterior-calibrated)
        restored=center+.35*m[:,1]*calibrated+.35*m[:,2]*gradient(calibrated)+.28*m[:,3]*phase
        clean_rx=aligned+.45*m[:,4]
        output=(clean*y+(1-clean)*restored)*scale
        if aux:
            return output,clean_rx*scale,logits,state
        return output
