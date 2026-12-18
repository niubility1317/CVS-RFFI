"""Local and global native-IQ restoration using the same frozen SRK1 signal prior."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from signed_risk import Recovery as Parent
from risk_field import FOLDS,FoldLinear
from coherent_consensus import phase_tie
from iq_inverse import delay
from sample_field import rms
from feature_rank import waveform
from panel import NATIVE_DETAIL_ARMS as ARMS

RULES=("raw","whole","local","mask","all","hybrid")
REGIONS=8
START=5
N=START+2*REGIONS
FEATURES=16*5+N+2
BOOST=16.


def first(key):
    return ARMS[ARMS.index(key)//6*6]


def group(key):
    i=ARMS.index(first(key))
    return ARMS[i:i+6]


def config(key):
    i,j=divmod(ARMS.index(key),6)
    return dict(identity=i>=1,physical=i>=2,swap=i==3,rule=RULES[j])


def tiles(y):
    # Overlapping raised-cosine masks sum to one. Time never wraps across the burst.
    n=y.size(1)
    x=(torch.arange(n,device=y.device,dtype=y.real.dtype)+.5)*REGIONS/n-.5
    d=(x[None]-torch.arange(REGIONS,device=y.device)[:,None]).abs()
    mask=.5+.5*torch.cos(math.pi*d.clamp_max(1))
    return mask/mask.sum(0,keepdim=True)


def transplant(y,z):
    # Keep literal received IQ as a distinct option. Equalize scale only on blends.
    raw=y/rms(y)*rms(z)
    shift=torch.zeros_like(y.real[:,:1])
    a,p=phase_tie(z,raw,shift)
    b,q=phase_tie(z,delay(raw,-24),1.-shift)
    aligned=torch.where(q>p,b,a)
    coherence=torch.maximum(p,q)
    delta=coherence.sqrt()*(aligned-z)
    mask=tiles(z)
    time=delta[:,None]*mask
    spec=torch.fft.fftshift(torch.fft.fft(delta),dim=-1)
    bands=torch.fft.ifft(torch.fft.ifftshift(spec[:,None]*mask,dim=-1))
    path=raw[:,None]-z[:,None]
    path=path*raw.real.new_tensor([.25,.5,.75])[None,:,None]
    waves=torch.cat((y[:,None],z[:,None]+path,(z+delta)[:,None],
                     z[:,None]+time,z[:,None]+bands),1)
    return waves,torch.cat((p,q),1)


def spectrum(x):
    return torch.fft.fftshift(torch.fft.fft(x,norm="ortho"),dim=-1)


def local_features(y,z,waves,coherence):
    scale=rms(z)
    u=y/rms(y)
    v=z/scale
    d=(waves-z[:,None])/scale[:,None]
    def describe(a,b,c):
        a=a.reshape(len(y),1,REGIONS,-1)
        b=b.reshape(len(y),1,REGIONS,-1)
        c=c.reshape(len(y),N,REGIONS,-1)
        raw=(a.conj()*c).mean(-1)
        prior=(b.conj()*c).mean(-1)
        q=c.abs().square().mean(-1).log1p()
        return torch.stack((raw.real,raw.imag,prior.real,prior.imag,q),-1).flatten(2)
    ids=torch.eye(N,device=y.device)[None].expand(len(y),-1,-1)
    result=torch.cat((describe(u,v,d),describe(spectrum(u),spectrum(v),spectrum(d)),
                      ids,coherence[:,None].expand(-1,N,-1)),2)
    return result


def physical_targets(y,s):
    # Train-only local energy in the *actual* additive realization, on the raw clock.
    scale=rms(y)
    n=(y-s)/scale
    return torch.cat([t.abs().square().reshape(len(y),REGIONS,-1).mean(2).log1p()
                      for t in (n,spectrum(n))],1)


class Estimator(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed=nn.Sequential(FoldLinear(FEATURES,96),nn.SiLU(),FoldLinear(96,96))
        self.context=nn.Sequential(FoldLinear(2048,128),nn.SiLU(),FoldLinear(128,96))
        self.noise=nn.Sequential(FoldLinear(96,64),nn.SiLU(),FoldLinear(64,16))
        self.mod=FoldLinear(16,96)
        self.protect=FoldLinear(96,4)
        self.read=nn.Sequential(FoldLinear(192,96),nn.SiLU(),FoldLinear(96,5))

    def forward(self,x,iq):
        b=len(x)
        h=self.embed(x.flatten(0,1)[None].expand(FOLDS,-1,-1))
        h=h.reshape(FOLDS,b,N,96)
        context=self.context(iq[None].expand(FOLDS,-1,-1))+h.mean(2)
        estimate=self.noise(context)
        cond=context+self.mod(estimate)
        states=self.protect(cond)
        fusion=F.silu(h+cond[:,:,None])
        shared=fusion.mean(2,True).expand_as(fusion)
        scores=self.read(torch.cat((fusion,shared),3).flatten(1,2)).reshape(FOLDS,b,N,5)
        return scores,estimate,states


def expected(scores):
    flipped=(scores[...,0]-math.log(BOOST)).sigmoid()
    return flipped*(2*scores[...,1].sigmoid()-1),flipped


def objective(output,effects,rx,noise,cfg):
    scores,estimate,states=output
    h=effects[...,0]
    base=h[:,0]
    diff=h[:,1:]-base[:,None]
    mask=(torch.arange(FOLDS,device=rx.device)[:,None]!=rx[None]).float()
    def reduce(per):
        return (per*mask).sum(1)/mask.sum(1).clamp_min(1)
    def bce(logit,label,weight):
        return F.binary_cross_entropy_with_logits(logit,label[None].expand_as(logit),
                reduction="none",pos_weight=logit.new_tensor(weight))
    event=bce(scores[...,0],diff.abs(),BOOST)
    sign=bce(scores[...,1],diff.relu(),1.)*diff.abs()[None]*BOOST
    main=reduce((event+sign).mean(2))
    goal=(effects[:,1:,1:]-effects[:,:1,1:])*scores.new_tensor([1.,32.,32.])
    fit=(scores[...,2:].tanh()-goal[None].tanh()).square()
    gap=reduce(fit[...,0].mean(2))
    features=reduce(fit[...,1:].mean((2,3)))
    status=(2*base+h[:,1]).long()
    role=F.cross_entropy(states.transpose(1,2),status[None].expand(FOLDS,-1),reduction="none")
    protect=reduce(role)
    delta=physical=main*0.
    if cfg["physical"]:
        a,b=slice(0,24),slice(24,48)
        if cfg["swap"]:
            noise=torch.cat((noise[b],noise[a],noise[48:]),0)
        error=estimate-noise[None]
        signed=expected(scores)[0]-diff[None]
        valid=mask[:,a]*mask[:,b]
        def pairs(x):
            cost=(x[:,a]-x[:,b]).square().mean(2)
            return (cost*valid).sum(1)/valid.sum(1).clamp_min(1)
        physical=reduce(error.square().mean(2))+pairs(error)
        delta=pairs(signed)
    # Keep the architecture identical across supervision ablations.
    total=main+.25*gap+float(cfg["identity"])*(.5*features+.25*protect)+physical+.5*delta
    return total.sum(),torch.stack([v.mean() for v in
                    (total,main,gap,features,protect,physical,delta)]).detach()


def weights(key,scores):
    rule=config(key)["rule"]
    utility,chance=scores.unbind(-1)
    lower=utility.mean(0)-utility.std(0,unbiased=False)
    ids=torch.arange(N,device=lower.device)[None]
    def pick(eligible):
        # First column is the explicit zero-correction alternative, including ties.
        idx=F.pad(lower.masked_fill(~eligible,-torch.inf),(1,0)).argmax(1)
        return F.one_hot(idx,N+1)[:,1:].to(lower)
    if rule=="raw":
        return pick(ids==0)
    if rule=="whole":
        return pick(ids<START)
    if rule=="local":
        return pick(ids>=START)
    if rule=="all":
        return pick(ids>=0)
    # Positive conditional benefit modulates each aligned time / frequency region.
    coeff=(lower/chance.mean(0).clamp_min(1.e-6)).clamp(0,1)
    mask=.5*coeff*(ids>=START)
    if rule=="mask":
        return mask
    local=lower[:,START:].amax(1)
    global_score=lower[:,:START].amax(1)
    return torch.where((global_score>=local)[:,None],pick(ids<START),mask)


def choose(key,z,waves,scores):
    w=weights(key,scores)
    # Preserve exact endpoints. Summing z+(y-z) introduces small complex rounding errors.
    edited=z+(w[:,:,None]*(waves-z[:,None])).sum(1)
    chosen=torch.where((w[:,0]==1)[:,None],waves[:,0],edited)
    return chosen,w


class Recovery(nn.Module):
    def __init__(self,key,n):
        super().__init__()
        first(key)
        self.key=key
        self.parent=Parent("SRK1",n).eval().requires_grad_(False)
        self.head=Estimator()

    @torch.no_grad()
    def measure(self,y):
        z=self.parent(y)
        waves,coherence=transplant(y,z)
        x=local_features(y,z,waves,coherence)
        ctx=waveform(self.parent.library.dsp,y,z)
        return z,waves,x,ctx

    @torch.no_grad()
    def proposals(self,y):
        z,waves,x,ctx=self.measure(y)
        scores=expected(self.head(x,ctx)[0])
        return z,waves,torch.stack(scores,-1)

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]
