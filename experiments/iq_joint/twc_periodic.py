"""An index-free submillion student. Share one editor across domains and iterations."""
import copy

import torch
from torch import nn
from torch.nn import functional as F

from observable_run import Observable
from iq_inverse import gradient,delay
from cycle_posterior import PERIOD
from sfx5_observation import CompressedContext
from sfx5_mobile import rms,phase_fit,tokens,Mix
from lcd6_shared import decode
from fingerprint_preserve import margin
from tca_compact import logits_kd
from panel import PERIODIC_KD_ARMS as KEYS
import bindings as b

# Reuse the same weights to refine the anchor in a second pass. All losses
# and sizes are common across apertures, only period and input length vary.
CONFIG = dict(zip(KEYS,(
    (domain,repeat,protocol)
    for domain,repeat in (("time",1),("time",2),("paired",1),("paired",2))
    for protocol in ("signal","identity","robust")
),strict=True))
NAMES = ("total","output","observation","anchor","edit","hidden","spectrum","soft","margin","gradient")


def spectrum(x,inverse=False):
    fn = torch.fft.ifft if inverse else torch.fft.fft
    return fn(x.unflatten(-1,(-1,256)),norm="ortho").flatten(-2)


def consensus(x):
    # Coherently combine homologous positions. No side information or batch pool.
    count = PERIOD[x.size(-1)]
    pad = (-x.size(-1))%count
    rows = F.pad(x,(0,pad)).unflatten(-1,(-1,count))
    valid = F.pad(torch.ones_like(x[:1].real),(0,pad)).unflatten(-1,(-1,count))
    return (rows.sum(1,True)/valid.sum(1,True)).expand_as(rows).flatten(1)[:,:x.size(-1)]


class PeriodicStudent(nn.Module):
    def __init__(self,key,source=None):
        super().__init__()
        self.domain,self.repeat,_ = CONFIG[key]
        self.base = Observable("O7") if source is None else copy.deepcopy(source)
        self.base.context.kernel = CompressedContext(self.base.context.kernel,64)
        self.edit = nn.Sequential(nn.Linear(7*32+3,64),Mix(1),Mix(4),Mix(8),nn.LayerNorm(64))
        # Joint anchor, time residual and complementary editor.
        self.proj = nn.Linear(64,3*32)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    @torch.no_grad()
    def observe(self,y):
        z,_,logit,_ = self.base.parts(y,"context")
        return z,logit

    def details(self,y,initial,logit):
        obs = self.base.context(y,initial,logit)
        scale = rms(obs)
        prob = logit.softmax(1)
        raw = y/rms(y)
        shifted = raw+prob[:,1:]*(delay(raw,-24)-raw)
        carrier = consensus(shifted)
        def run(x,spec):
            v = tokens(x)
            controls = torch.cat((prob,torch.full_like(prob[:,:1],spec)),1)
            h = self.edit(torch.cat((v,controls[:,None].expand(-1,v.size(1),-1)),2))
            return decode(self.proj(h),3),h
        z = obs
        accum = 0
        for _ in range(self.repeat):
            u = z/scale
            frame = torch.stack((u,raw,shifted,shifted-u,gradient(u),carrier,consensus(u)-u),1)
            work,h = run(frame,0.)
            if self.domain=="paired":
                other,hidden = run(spectrum(frame),1.)
                freq = spectrum(other,True)
                move = .5*(work[:,0]+freq[:,0])
                edits = torch.stack((freq[:,1],work[:,2]),1)
                h = .5*(hidden+h)
            else:
                move,edits = work[:,0],work[:,1:]
            z = z+(.09/self.repeat)*scale*move
            accum = accum+(.035/self.repeat)*scale[:,None]*edits
        return z+accum.sum(1),obs,z,accum,h

    def forward(self,y):
        return self.details(y,*self.observe(y))[0]


def groups(net):
    net.requires_grad_(False)
    kernel = net.base.context.kernel
    first = nn.ModuleList([kernel.local,kernel.encode,kernel.decode])
    late = nn.ModuleList([kernel.slow,kernel.global_affine,kernel.up,net.edit,net.proj])
    return (list(first.requires_grad_(True).parameters()),list(late.requires_grad_(True).parameters()))


def objective(net,key,aux,q,reader,transform,side,progress,*,details=None,clean_count=4,
              signal_kd=.012,auxiliary_scale=1.,return_scores=False):
    _,_,protocol = CONFIG[key]
    if details is None:
        details = net.details(q["y"],q["initial"],q["logit"])
    out,obs,z,edits,h = details
    scale = rms(q["final"])
    def distance(x,t):
        return ((x-phase_fit(t,x))/scale).abs().square().mean(1)
    wave = distance(out,q["final"])
    base = distance(obs,q["observation"]).mean()
    anchor = distance(z,q["z"]).mean()
    ref = q["edits"]
    turn = (z.detach()*q["z"].conj()).mean(-1,True)
    ref = ref*(turn/turn.abs().clamp_min(1.e-8))[:,None]
    edit = ((edits-ref).abs().square().mean((1,2))/
            (ref.abs().square().mean((1,2))+(.008*scale.flatten()).square())).mean()
    hidden = F.smooth_l1_loss(aux(h.reshape(len(h),16,-1,64).mean(2)),q["features"])
    def profile(x):
        return (spectrum(x/scale).abs()+.025).log()
    spectral = F.smooth_l1_loss(profile(out),profile(q["final"]),reduction="none").mean(1)
    scores,feat = b.forward(reader,transform(out),side)
    clean,target = q["clean_scores"],q["teacher_scores"]
    confidence,label = clean.softmax(1).max(1)
    old = margin(target,label)
    current = margin(scores,label)
    kd = logits_kd(scores,target)
    hint = 1-F.cosine_similarity(feat.flatten(1),q["teacher_feature"],dim=1)
    injury = (old>0)*F.relu(old.clamp(0,2)-current-.03)
    risk = confidence*(F.softplus(-current)+.75*injury)
    # Hard examples are determined only from the clean and corrupted source packets.
    weight = torch.ones_like(wave)
    if protocol=="robust":
        a,both = (old[:48]>0).chunk(2)
        uncertain = F.pad((a!=both).float().repeat(2),(0,4))
        weight = 1+.8*uncertain+.6*(confidence*(old<1)).detach()
        weight = weight/weight.mean()
    ramp = min(1.,progress/.35)
    soft = (weight*(kd+.5*hint)).mean()
    margin_loss = (weight*risk).mean()
    signal = (weight*wave).mean()+.3*wave[-clean_count:].mean()
    wc,wm = {"signal":(signal_kd,0.),"identity":(.065,.035),"robust":(.05,.045)}[protocol]
    loss = (signal+auxiliary_scale*(.40*base+.4*anchor+.01*edit+.04*hidden)
            +.08*(weight*spectral).mean()
            +ramp*(wc*soft+wm*margin_loss))
    log = torch.stack((loss,signal,base,anchor,edit,hidden,spectral.mean(),soft,margin_loss)).detach()
    return (loss,log,scores) if return_scores else (loss,log)
