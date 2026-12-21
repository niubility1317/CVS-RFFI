"""Reversible within-packet frequency tracking and two-scale spectral innovations."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from panel import FREQUENCY_TRACKING_ARMS as KEYS
from sfx5_mobile import rms,phase_fit
import twc_filtered_modes as prior


# Input to the channel estimator, reversible slope correction and spectral features.
CONFIG = dict(zip(KEYS,(
    (channel,track,spectral,loss)
    for channel,track,spectral in (("local",True,False),("joint",True,False),
                                    ("joint",False,True),("joint",True,True))
    for loss in ("signal","weak","window")
),strict=True))
NAMES = prior.modes.mp.NAMES[:-1]+("window_loss","gradient")


@torch.no_grad()
def ramp(x,pilot):
    # A single rule for both apertures. No clean test references or packet pooling.
    v = (x*pilot.conj()).reshape(len(x),-1,64).mean(-1)
    omega = torch.angle((v[:,1:]*v[:,:-1].conj()).mean(1))
    step = 2
    while step<=v.size(1)//2:
        c = (v[:,step:]*v[:,:-step].conj()).mean(1)
        omega = omega+torch.angle(c*torch.exp(-1j*omega*step))/step
        step *= 2
    turns = omega*v.size(1)/(2*math.pi)
    omega = omega*turns.square()/(turns.square()+.12**2)
    t = torch.arange(v.size(1),device=x.device)
    before = v.mean(1).abs().square()
    after = (v*torch.exp(-1j*omega[:,None]*t)).mean(1).abs().square()
    remaining = (v.abs().square().mean(1)-after).clamp_min(1.e-5)
    gain = v.size(1)*(after-before).clamp_min(0)/remaining
    slope = (omega/64)*(gain/(gain+12.)).square()
    pos = torch.arange(x.size(1),device=x.device)-.5*(x.size(1)-1)
    return torch.exp(1j*slope[:,None]*pos)


@torch.no_grad()
def innovation(x,correction,residual,width):
    # Sine-window power complement with 50% overlap. Use the local residual
    # spectrum and the candidate inverse in a common feature scale.
    hop = width//2
    win = torch.sin((torch.arange(width,device=x.device)+.5)*(math.pi/width))
    def spec(z):
        blocks = F.pad(z,(hop,hop)).unfold(1,width,hop)
        return torch.fft.fft(blocks*win,norm="ortho")
    signal = spec(x)
    diff = spec(correction)
    power = signal.abs().square()
    noise = spec(residual).abs().square()
    # Smooth the powers without mixing packets or overemphasizing near-nulls.
    p = power+.2*power.mean(-1,True)
    ratio = p/(p+.5*noise+.5*noise.mean(-1,True)).clamp_min(1.e-8)
    delta = ratio*diff-(1-ratio)*signal
    parts = torch.fft.ifft(delta,norm="ortho")*win
    return (parts[:,:-1,hop:]+parts[:,1:,:hop]).flatten(1)


class FrequencyStudent(prior.FilteredStudent):
    def __init__(self,key,n,source=None):
        super().__init__("FMR6",n,source)
        self.method,self.track,self.spectral,_ = CONFIG[key]
        if self.spectral:
            # Preserve the same initialization on all existing feature columns.
            before = self.embed
            with torch.random.fork_rng(devices=[]):
                self.embed = nn.Conv2d(38*4,64,1)
            with torch.no_grad():
                w = self.embed.weight.view(64,38,4)
                old = before.weight.view(64,34,4)
                w[:,:32].copy_(old[:,:32])
                w[:,32:36].zero_()
                w[:,36:].copy_(old[:,32:])
                self.embed.bias.copy_(before.bias)

    def coordinates(self,initial):
        if not self.track:
            return None
        first = self.frame.mix.new_zeros(1,prior.modes.RANK)
        first[:,0] = math.sqrt(self.frame.n)
        return ramp(initial/rms(initial),self.frame.synthesis(first))

    def channel(self,x,y,valid):
        a,b,c,extra,state = prior.estimate(self.method,self.frame,x,y,valid)
        if self.spectral:
            extra += [innovation(x,c,a,k) for k in (64,256)]
        return a,b,c,extra,state


groups = prior.groups


def objective(net,key,aux,data,reader,transform,side,progress):
    details = net.details(data["y"],data["initial"],data["logit"])
    style = CONFIG[key][-1]
    out = details[0]
    loss,log = prior.modes.mp.previous.objective(
        net,"PWC0",aux,data,reader,transform,side,progress,details=details,
        clean_count=len(out)//13,signal_kd=.002 if style=="weak" else .012)
    x = (out/rms(out)).reshape(-1,256)
    clean = data["paired_iq"]
    t = (clean/rms(clean)).reshape(-1,256)
    window = (x-phase_fit(t,x)).abs().square().mean()
    if style=="window":
        loss = loss+.1*window
    return loss,torch.cat((loss.detach().view(1),log[1:],window.detach().view(1)))


def accumulate(net,key,aux,data,reader,transform,side,progress):
    return prior.accumulate(net,key,aux,data,reader,transform,side,progress,objective_fn=objective)
