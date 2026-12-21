"""Packet-conditioned inverse with a local gain estimate and a source covariance posterior."""
import torch
from torch import nn
from torch.nn import functional as F

import twc_cycle_modes as modes
from twc_multipath import echo_features
from panel import FILTERED_MODAL_ARMS as KEYS
from sfx5_mobile import phase_fit, rms

CONFIG = dict(zip(KEYS,(
    (kind,loss)
    for kind in ("local","posterior","joint","tracked")
    for loss in ("signal","complex","emphasis")
),strict=True))
NAMES = modes.mp.NAMES[:-1]+("phase_sensitive","weighted_edit","gradient")


def gain_change(measured,residual,valid,window):
    # Estimate a slow complex multiplicative change in the predicted received IQ.
    # Shrink toward unity where the direct estimate has little energy.
    pred = measured*valid-residual
    power = pred.abs().square()
    corr = pred.conj()*residual
    feats = torch.stack((power,corr.real,corr.imag,residual.abs().square()),1)
    a,b,c,noise = F.avg_pool1d(feats,window,1,window//2,count_include_pad=False).unbind(1)
    return torch.complex(b,c)/(a+.5*noise+.04)


def update_posterior(frame,x,correction,noise,factor):
    coeff = frame.analysis(x+correction)
    shrink = frame.energy/(frame.energy+factor*noise+.0001)
    return frame.synthesis(coeff*shrink)-x


@torch.no_grad()
def estimate(kind,frame,x,y,valid):
    residual,adjoint,correction = echo_features(x,y,valid)
    fast = gain_change(y,residual,valid,33)
    slow = gain_change(y,residual,valid,129)
    drift = .5*(fast+slow)
    if kind=="tracked":
        g = 1+drift
        fixed = y*((g.conj()+.08)/(g.abs().square()+.08))
        residual,adjoint,correction = echo_features(x,fixed,valid)
    noise = residual.abs().square().mean(1,True)
    if kind=="local":
        extra = [fast*x,slow*x]
    elif kind=="posterior":
        extra = [update_posterior(frame,x,correction,noise,a) for a in (.25,2.)]
    else:
        extra = [drift*x,update_posterior(frame,x,correction,noise,1.)]
    def energy(z):
        return (z.abs().square().mean(1,True)+1.e-6).log()/6.
    context = torch.cat([energy(z) for z in
                         (residual,correction,fast,slow,fast-slow,valid*(y-x))],1)
    return residual,adjoint,correction,extra,context


class FilteredStudent(modes.ModalStudent):
    def __init__(self,key,n,prior=None):
        super().__init__("CSM0",n,prior)
        self.method = CONFIG[key][0]
        self.embed = nn.Conv2d(34*4,64,1)
        self.state = nn.Sequential(nn.Linear(6,32),nn.SiLU(),nn.Linear(32,128))
        nn.init.zeros_(self.state[-1].bias)
        nn.init.zeros_(self.state[-1].weight)

    def channel(self,x,y,valid):
        return estimate(self.method,self.frame,x,y,valid)

    def condition(self,hidden,context):
        log_gain,shift = self.state(context).chunk(2,1)
        return hidden*(1+.4*log_gain.tanh()[:,:,None,None])+.2*shift[:,:,None,None]


def groups(net):
    early,late = modes.groups(net)
    return early,late+list(net.state.requires_grad_(True).parameters())


def objective(net,key,aux,data,reader,transform,side,progress):
    details = net.details(data["y"],data["initial"],data["logit"])
    out = details[0]
    loss,log = modes.mp.previous.objective(net,"PWC0",aux,data,reader,transform,side,progress,
                                           details=details,clean_count=len(out)//13)
    target = data["final"]
    scale = rms(target)
    direct = ((out-target)/scale).abs().square().mean()
    change = ((data["initial"]-phase_fit(target,data["initial"]))/scale).abs().square().mean(1)
    error = ((out-phase_fit(target,out))/scale).abs().square().mean(1)
    # Avoid any batch-dependent normalization; clean/paired rows split evenly.
    weight = (change/.015).clamp(.2,3.)
    weighted = (error*weight).mean()
    style = CONFIG[key][1]
    if style=="complex":
        loss = loss+.35*direct
    elif style=="emphasis":
        loss = loss+.6*weighted
    return loss,torch.cat((loss.detach().view(1),log[1:],direct.detach().view(1),
                          weighted.detach().view(1)))


def accumulate(net,key,aux,data,reader,transform,side,progress,*,objective_fn=objective):
    # Original ordering is [24 first draws, 24 second draws, 4 clean].
    if len(data["y"])!=52:
        raise ValueError("Expected 24 pairs and four controls")
    total = 0.
    for index in (0,1):
        part = {k:v[index::2] for k,v in data.items()}
        loss,log = objective_fn(net,key,aux,part,reader,transform,side,progress)
        (.5*loss).backward()
        total = total+.5*log
    return total[0],total
