"""Two physical coordinate systems distilled into a common time-frequency editor."""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F

from iq_inverse import iq,delay,gradient
from cycle_posterior import carrier,invert,PERIOD
from coherent_consensus import phase_tie
from lcd6_shared import decode
from sfx5_mobile import Mix,rms,tokens,core
from fingerprint_preserve import margin
from tca_compact import logits_kd
from panel import DUAL_FRAME_ARMS as KEYS
import bindings as b

# Soft/hard identity trade-off, IQ supervision, shared repetitions, phase equivariance.
RECIPES = ((.035,.01,1.,1,False),(.08,.025,1.,1,False),(.16,.05,.65,1,False),
           (.035,.01,1.,2,False),(.08,.025,1.,2,False),(.16,.05,.65,2,False),
           (.035,.01,1.,1,True),(.08,.025,1.,1,True),(.16,.05,.65,1,True),
           (.035,.01,1.,2,True),(.08,.025,1.,2,True),(.16,.05,.65,2,True))
CONFIG = dict(zip(KEYS,RECIPES,strict=True))
NAMES = ("loss","wave","anchor","edits","feature","class","soft","distill","gradient")


def spectrum(x,inverse=False):
    op = torch.fft.ifft if inverse else torch.fft.fft
    return op(x.reshape(len(x),-1,256),norm="ortho").flatten(1)


class DualFrame(nn.Module):
    def __init__(self,n,key,teacher=None):
        super().__init__()
        self.n = n
        self.repeats,self.rotation = CONFIG[key][-2:]
        if teacher is None:
            from observable_run import Observable
            from coherent_modes import CoherentModes
            self.obs = Observable("O7")
            mode = CoherentModes("CM3",n)
        else:
            prior = core(teacher).tc.prior
            self.obs = copy.deepcopy(prior.base)
            mode = prior.modes
        self.obs.context.kernel = self.obs.context.kernel.local
        self.front = copy.deepcopy(mode.front)
        self.timing = copy.deepcopy(mode.timing)
        self.channel = copy.deepcopy(mode.channel)
        self.register_buffer("pilot",mode.basis[:1].detach().clone()*math.sqrt(n))
        self.requires_grad_(False)
        self.stem = nn.Linear(8*32+12,64)
        self.layers = nn.Sequential(Mix(1),Mix(4),Mix(8))
        self.norm = nn.LayerNorm(64)
        self.correct = nn.Linear(64,128)
        nn.init.normal_(self.correct.weight,std=.0002)
        nn.init.zeros_(self.correct.bias)

    @torch.no_grad()
    def observe(self,y):
        a = self.obs(y)
        unit = y/rms(y)
        ahead = delay(unit,-24)
        period = PERIOD[self.n]
        inputs = (unit,ahead,gradient(unit),unit*self.pilot.conj(),
                  ahead*self.pilot.conj(),unit*delay(unit,period).conj())
        h = self.front(torch.cat([iq(x) for x in inputs],1))
        p = self.timing(h).softmax(1)
        state = self.channel(h)
        shift = p[:,2:3]
        obs = unit+shift*(ahead-unit)
        fixed = invert(obs*carrier(obs,self.pilot).conj(),state)
        cm,match = phase_tie(a/rms(a),fixed,shift)
        return a,cm,torch.cat((p,state,match),1)

    def details(self,y,a,cm,info):
        scale = rms(a)
        u = a/scale
        obs = y/rms(y)
        shift = info[:,2:3]
        v = obs+shift*(delay(obs,-24)-obs)
        if self.rotation:
            phase = (u*self.pilot.conj()).mean(1,True)
            turn = torch.where(phase.abs()>1.e-6,phase/phase.abs().clamp_min(1.e-6),torch.ones_like(phase))
        else:
            turn = torch.ones_like(u[:,:1])
        x = torch.stack((u,obs,v,cm,v-u,gradient(u),spectrum(u),spectrum(cm-u)),1)
        h = self.stem(torch.cat((tokens(x*turn[:,None].conj()),
                                  info[:,None].expand(-1,self.n//16,-1)),2))
        for _ in range(self.repeats):
            h = self.layers(h)
        h = self.norm(h)
        z,s,t,f = decode(self.correct(h),4).unbind(1)
        anchor = a+.12*scale*turn*z
        branch = .035*scale[:,None]*turn[:,None]*torch.stack((spectrum(s,True),t),1)
        output = anchor+branch.sum(1)+.04*scale*turn*f
        return output,anchor,branch,h

    def forward(self,y):
        return self.details(y,*self.observe(y))[0]


def objective(net,k,aux,q,reader,transform,side):
    risk,soft,wave,_,_ = CONFIG[k]
    out,z,edit,h = net.details(*[q[t] for t in ("y","a","cm","info")])
    scale = rms(q["final"])
    def distance(x,target):
        return (((x-target)/scale).abs().square().mean(1)+1.e-7).sqrt()
    err = distance(out,q["final"])
    primary = err.mean()+.25*err[-4:].mean()
    tc = distance(z,q["z"]).mean()
    target = q["edits"]
    edits = ((edit-target).abs().square().mean((1,2))/(target.abs().square().mean((1,2))
             +(.01*scale.flatten()).square())).mean()
    latent = aux(h.reshape(len(h),16,-1,64).mean(2))
    hidden = F.smooth_l1_loss(latent,q["features"])
    score,feat = b.forward(reader,transform(out),side)
    conf,label = q["clean_scores"].softmax(1).max(1)
    t = q["teacher_scores"]
    before = margin(t,label)
    after = margin(score,label)
    weights = conf*(1+.5*(before>0).float())
    identity = (weights*(F.softplus(-after)+.65*F.relu(before.clamp(0,2)-after-.05))).mean()
    pred = (.75*logits_kd(score,t)+.25*logits_kd(score,q["clean_scores"])).mean()
    feature = (1-F.cosine_similarity(feat.flatten(1),q["teacher_feature"])).mean()
    loss = wave*(primary+.3*tc+.025*edits+.05*hidden)+risk*identity+soft*(pred+feature)
    return loss,torch.stack((loss,primary,tc,edits,hidden,identity,pred,feature)).detach()
