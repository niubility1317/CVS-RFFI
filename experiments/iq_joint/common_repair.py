"""Synthesize a new single-packet waveform from an independently frozen SRK1 prior."""
import torch
from torch import nn
from torch.nn import functional as F
from direction_student import Block, rms
from signed_risk import Recovery as Parent
from panel import COMMON_REPAIR_ARMS as ARMS


def first(key):
    return ARMS[ARMS.index(key)//3*3]


def group(key):
    i=ARMS.index(first(key))
    return ARMS[i:i+3]


def config(key):
    i,j=divmod(ARMS.index(key),3)
    return dict(strata=i>0,joint=i==2 or i>=4,sequence=i>=3,
                simulate=i>=5,twins=i>=6,swap=i==7,rule=("full","soft","selective")[j])


def unit(x):
    return F.normalize(x.flatten(1),dim=1,eps=1.e-12)


def patches(x):
    b,s=x.shape[:2]
    return x.reshape(b,s,2,16,16).transpose(2,3).reshape(b,s,16,32)


def waveform(t):
    b,s=t.shape[:2]
    return t.reshape(b,s,16,2,16).transpose(2,3).reshape(b,s,2,256)


class Generator(nn.Module):
    """Mix local and spectral features. Estimated nuisance drives a low-rank residual."""
    def __init__(self):
        super().__init__()
        w=112
        self.entry=nn.Linear(96,w)
        self.position=nn.Parameter(torch.zeros(1,1,16,w))
        self.view=nn.Parameter(torch.zeros(1,6,1,w))
        self.encode=nn.Sequential(Block(w,1),Block(w,2),nn.LayerNorm(w))
        self.noise=nn.Sequential(nn.Linear(w,w),nn.SiLU(),nn.Linear(w,32))
        self.down=nn.Linear(32,16,bias=False)
        self.local=nn.Linear(w,16)
        self.up=nn.Linear(16,w,bias=False)
        self.mix=nn.Sequential(Block(w,4),Block(w,8),Block(w,1),nn.LayerNorm(w))
        self.field=nn.Linear(w,32)
        self.out=nn.Sequential(nn.Linear(2*w,w),nn.SiLU(),nn.Linear(w,5))
        self.register_buffer("center",torch.zeros(()))

    def forward(self,obs,prior):
        # FFT describes within-frame change. No batch or other-packet statistics.
        change=torch.fft.rfft(obs-prior,dim=-1,norm="ortho")
        spectrum=torch.cat((change.real,change.imag[...,1:-1]),-1)
        h=torch.cat([patches(t) for t in (obs,prior,spectrum)],-1)
        h=self.encode(self.entry(h)+self.position+self.view[:,:h.size(1)])
        noise=self.noise(h)
        h=self.mix(h+self.up(self.down(noise)*self.local(h).tanh()))
        scores=self.out(torch.cat((h.mean((1,2)),h.amax((1,2))),-1))
        return waveform(self.field(h)),scores[:,:4],scores[:,4]+self.center,waveform(noise)


def noise_target(noise,swap):
    if not swap:
        return noise
    return torch.cat((noise[24:48],noise[:24],noise[48:]),0)


def objective(prediction,targets,cfg):
    field,logits,size,noise=prediction
    state,goal,slope,joint,seq,delta=targets
    # state bit 0: SRK1 misses. Bit 1: AVP14 misses. Labels only exist on source.
    miss=state%2
    teach=unit(slope)
    if cfg["joint"]:
        teach=teach+.65*unit(joint)
    if cfg["sequence"]:
        teach=teach+.65*unit(seq)
    target=unit(teach)
    guess=unit(field)
    active=miss.float()
    # Fit direction only when a correction is needed. Both-correct supervision
    # is a zero-action loss, distinct from the four-state posterior.
    emphasis=(1.+2.*(state==3)) if cfg["strata"] else torch.ones_like(active)
    mask=active*emphasis
    denom=mask.sum().clamp_min(1.)
    orient=((1.-(guess*target).sum(1))*mask).sum()/denom
    amplitude=(F.smooth_l1_loss(size,goal,reduction="none")*mask).sum()/denom
    probability=logits.softmax(-1)[:,1::2].sum(-1)
    if cfg["strata"]:
        event=F.cross_entropy(logits,state)
        keep=(probability.square()*(state==0)).sum()/(state==0).sum().clamp_min(1)
    else:
        binary=torch.stack((logits[:,::2].logsumexp(1),logits[:,1::2].logsumexp(1)),1)
        event=F.cross_entropy(binary,miss)
        keep=event.new_zeros(())
    simulation=event.new_zeros(())
    paired=event.new_zeros(())
    if cfg["simulate"]:
        actual=noise_target(delta,cfg["swap"])
        simulation=F.smooth_l1_loss(noise,actual)
        if cfg["twins"]:
            a,b=slice(0,24),slice(24,48)
            contrast=F.smooth_l1_loss(noise[a]-noise[b],actual[a]-actual[b])
            d=(miss[a]-miss[b]).float()
            order=(d*(probability[a]-probability[b]))
            rank=((.25-order).relu()*d.abs()).sum()/d.abs().sum().clamp_min(1)
            both=active[a]*active[b]
            align=((guess[a]-guess[b])*(target[a]-target[b])).sum(1)
            gap=(1-(target[a]*target[b]).sum(1)).clamp_min(0)
            paired=contrast+rank+((.35*gap-align).relu()*both).sum()/both.sum().clamp_min(1)
    loss=orient+.2*amplitude+.6*event+.35*keep+simulation+.2*paired
    return loss,torch.stack([loss,orient,amplitude,event,keep,simulation,paired]).detach()


def choose(key,z,move,scores):
    p=scores[:,0]
    factor={"full":torch.ones_like(p),"soft":p,"selective":(p>=.5).to(p)}[config(key)["rule"]]
    return z+factor[:,None]*move,torch.stack((factor,p,scores[:,1]),1)


class Recovery(nn.Module):
    def __init__(self,key,n):
        super().__init__()
        self.key=key
        self.parent=Parent("SRK1",n).eval().requires_grad_(False)
        self.head=Generator()

    @property
    def library(self):
        return self.parent.library

    @torch.no_grad()
    def proposals(self,y):
        z=self.parent(y)
        # Adjoint of the fixed input transform only. No classifier at deployment.
        with torch.inference_mode(False),torch.enable_grad():
            u=z.detach().clone().requires_grad_(True)
            origin=self.library.dsp(u)
            with torch.no_grad():
                field,post,size,_=self.head(self.library.dsp(y/rms(y)),origin.detach())
            native=torch.autograd.grad(origin,u,field)[0]
        ratio=size.clamp(-18.,0.).exp()
        energy=native.abs().square().mean(1,True).sqrt().clamp_min(1.e-15)
        move=ratio[:,None]*rms(z)*native/energy
        p=post.softmax(-1)[:,1::2].sum(-1)
        return z,move,torch.stack((p,ratio),1)

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]
