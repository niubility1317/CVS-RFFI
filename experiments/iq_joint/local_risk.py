"""Estimate the conditional reliability of a frozen noise estimate from a single burst."""
import torch
from torch import nn
from torch.nn import functional as F

from band_repair import rms
from paired_front import Cleaner, PERIOD, delay
from panel import LOCAL_RISK_ARMS as KEYS

PARENT = "BTL1"
STRIDE = 8
CONFIG = {KEYS[0]:"energy_matched",KEYS[1]:"local"}
FIELDS = ("loss","mean_error","second_error","gain","uncertainty","removed","grad")


def group_keys(g):
    if g!=0:
        raise ValueError("One local calibration")
    return KEYS


def block(t):
    return t.reshape(len(t),-1,STRIDE).mean(-1)


def features(y,noise,sigma):
    # Keep phase-equivariant inputs; the head uses phase-invariant correlations.
    raw = y/rms(y)
    e = noise/rms(y)
    estimate = raw-e
    p = PERIOD[y.shape[1]]
    channels = [block(sigma),block(sigma.square())]
    for t in (raw,estimate,e,raw-delay(raw,1),estimate-delay(estimate,1)):
        channels.append(.2*(block(t.abs().square())+1.e-8).log())
    for a,b in ((estimate,e),(raw,delay(raw,1)),(estimate,delay(estimate,1)),
                (raw,delay(raw,p)),(estimate,delay(estimate,p)),(e,delay(e,p))):
        r = block(a*b.conj())
        scale = (block(a.abs().square())*block(b.abs().square())+1.e-12).sqrt()
        channels.extend((r.real/scale,r.imag/scale))
    return torch.stack(channels,1)


class Risk(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Conv1d(19,64,1)
        self.blocks = nn.ModuleList(nn.Sequential(nn.GroupNorm(8,64),nn.SiLU(),
            nn.Conv1d(64,64,5,padding=2*d,dilation=d,groups=8),nn.SiLU(),
            nn.Conv1d(64,64,1)) for d in (1,2,4,8))
        self.output = nn.Conv1d(128,2,1)

    def forward(self,values):
        h = self.inp(values)
        for layer in self.blocks:
            h = h+layer(h)
        a,b = self.output(torch.cat((h,h.mean(-1,True).expand_as(h)),1)).unbind(1)
        mean = 1.5*a.tanh()+.5
        spread = 1.5*b.sigmoid()
        return mean,spread


def coefficient(y,signal,noise):
    weight = block(noise.abs().square())
    stabilizer = .001*weight.mean(1,True)+1.e-9*rms(y).square()
    return (block((y-signal)*noise.conj()).real/(weight+stabilizer)).clamp(-1,2)


def gains(mean,spread,noise):
    # The scalar ablation has the same noise removal energy for *each* packet.
    local = (mean-spread).clamp(0.,1.).repeat_interleave(STRIDE,dim=-1)
    power = noise.abs().square()
    matched = ((local.square()*power).sum(1,True)/power.sum(1,True).clamp_min(1.e-20)).sqrt()
    return local,matched


class Recovery(nn.Module):
    def __init__(self,key,backbone,n):
        super().__init__()
        self.key,self.backbone,self.n = key,backbone,n
        self.mode = CONFIG[key]
        self.cleaner = Cleaner(n)
        self.risk = Risk()

    def corrections(self,y):
        noise,sigma = self.cleaner(y)
        stats = self.risk(features(y,noise,sigma))
        local,matched = gains(*stats,noise)
        return {"local":local*noise,"energy_matched":matched*noise}

    def forward(self,y):
        if y.ndim!=2 or y.size(1)!=self.n or y.dtype!=torch.complex64:
            raise ValueError("Expected single-packet native IQ")
        return self.backbone(y-self.corrections(y)[self.mode])


@torch.no_grad()
def grouped(models,y):
    net = next(iter(models.values()))
    if any(k!=m.key for k,m in models.items()):
        raise ValueError("Wrong mapping")
    estimates = net.corrections(y)
    return {k:net.backbone(y-estimates[m.mode]) for k,m in models.items()}


def objective(net,y,signal):
    with torch.no_grad():
        noise,sigma = net.cleaner(y)
        target = coefficient(y,signal,noise)
        x = features(y,noise,sigma)
    mu,sd = net.risk(x)
    # Joint first and second moments of the bounded, per-block projection.
    first = (mu-target).square().mean()
    second = (mu.square()+sd.square()-target.square()).square().mean()
    loss = first+.25*second
    with torch.no_grad():
        gain,_ = gains(mu,sd,noise)
        change = (rms(noise*gain)/rms(y)).mean()
        return loss,torch.stack((loss.detach(),first,second,gain.mean(),sd.mean(),change))
