"""Learn a compact TC1 and a residual edit from the smaller BTL1 teacher."""
import copy

import torch
from torch import nn
from torch.nn import functional as F

import bindings as b
import twc_shared_axial as axial
from panel import BTL_RESIDUAL_ARMS as KEYS
from sfx5_mobile import phase_fit,rms
from tca_compact import logits_kd
from twc_periodic import spectrum

PARENT = "BTL1"
CONFIG = dict(zip(KEYS,(
    (untied,style,gain)
    for untied in (False,True)
    for style in ("keep","margin","edits","boundary")
    for gain in (.75,1.,1.25)
),strict=True))
NAMES = ("total","output","observation","anchor","hidden","spectrum","soft","protect",
         "correction","boundary","timing","aligned","tail","gradient")


def group_keys(group):
    if group not in range(8):
        raise ValueError("Wrong residual fit group")
    return KEYS[group*3:group*3+3]


class Student(nn.Module):
    def __init__(self,key,n,teacher=None):
        super().__init__()
        self.plan = CONFIG[key]
        self.n = n
        self.core = axial.SharedAxial("RAX6",n,teacher.prior if teacher is not None else None)
        if self.plan[0]:
            pair = self.core.layers.axes
            self.core.layers = nn.Sequential(*pair,*copy.deepcopy(pair),*self.core.layers.out)

    def run(self,y,initial,logits):
        output,obs,z,edits,h = self.core.details(y,initial,logits)
        # Native observation and the complete predicted edit direction.
        return output,obs,z,edits,h

    def forward(self,y):
        if y.ndim!=2 or y.size(1)!=self.n or y.dtype!=torch.complex64:
            raise ValueError("Wrong packet geometry")
        out,obs,*_ = self.run(y,*self.core.observe(y))
        return combine(out,obs,self.plan[2])


def combine(out,obs,gain):
    return out if gain==1. else obs+gain*(out-obs)


@torch.no_grad()
def grouped(models,y):
    first = next(iter(models.values()))
    if any(m.plan!=CONFIG[k] or m.plan[:2]!=first.plan[:2] for k,m in models.items()):
        raise ValueError("Incompatible fit in shared prediction")
    out,obs,*_ = first.run(y,*first.core.observe(y))
    return {k:combine(out,obs,m.plan[2]) for k,m in models.items()}


def groups(net):
    return axial.groups(net.core)


def objective(net,k,aux,data,reader,transform,side,progress,*,response=1.,paired=0.,repair=0.,edit_gain=0.):
    _,style,gain = CONFIG[k]
    if gain!=1. or net.plan!=CONFIG[k]:
        raise ValueError("Only the center export may be fitted")
    y = data["y"]
    raw,logit = net.core.align_wave(y)
    inputs = axial.timing.teaching_inputs(data,raw,logit,progress)
    out,obs,z,edits,h = net.run(y,*inputs)
    target = data["final"]
    scale = rms(target)

    def distance(x,t):
        return ((x-phase_fit(t,x))/scale).abs().square().mean(1)

    errors = distance(out,target)
    wave = errors.mean()+.3*errors[-2:].mean()
    base = distance(obs,data["observation"]).mean()
    split = style in ("edits","boundary")
    anchor = distance(z,data["tc"] if split else data["anchor"]).mean()
    correction = wave.new_zeros(())
    if split:
        # Instead of imitating the two original direction branches, supervise
        # the edit before the decision and the full final change from that edit.
        v = data["anchor"]-data["tc"]
        f = data["final"]-data["anchor"]
        delta = torch.stack((v,f),1)
        turn = (z.detach()*data["tc"].conj()).mean(1,True)
        delta = delta*(turn/turn.abs().clamp_min(1.e-8))[:,None]
        denom = delta.abs().square().mean(2)+(.02*scale).square()
        correction = ((edits-delta).abs().square().mean(2)/denom).mean()
    hidden = F.smooth_l1_loss(aux(h.reshape(len(y),16,-1,64).mean(2)),data["features"])
    def profile(x):
        return (spectrum(x/scale).abs()+.025).log()
    spec = F.smooth_l1_loss(profile(out),profile(target))
    ramp = min(1.,max(0.,(progress-.25)/.25))
    rendered = out + ramp*edit_gain*edits.sum(1) if edit_gain else out
    scores,feature = b.forward(reader,transform(rendered),side)
    original,clean = data["teacher_scores"],data["clean_scores"]
    hint = 1-F.cosine_similarity(feature.flatten(1),data["teacher_feature"],dim=1)
    soft = (logits_kd(scores,original)+.5*hint).mean()
    guard,noise = axial.protection(scores,clean,original)
    confidence,label = clean.softmax(1).max(1)
    old = axial.margin(original,label)
    current = axial.margin(scores,label)
    trusted = (confidence>=.90)*confidence
    weak = (old>0.)&(old<1.5)
    boundary = (trusted*weak*F.softplus(.25-current)).mean()
    timing = F.kl_div(logit.log_softmax(1),data["logit"].softmax(1),reduction="batchmean")
    early = ((raw-data["initial"])/rms(y)).abs().square()
    whole,tail = early.mean(),early[:,-24:].mean()
    margin = style in ("margin","boundary")
    loss = (wave+.4*base+.4*anchor+.04*hidden+.08*spec+.012*response*min(1.,progress/.35)*soft
            +(.3 if progress<.1 else .12)*timing+.3*whole+.06*tail+.004*correction
            +ramp*((.032 if margin else .016)*guard+(.025 if margin else 0.)*boundary))
    if paired or repair:
        recovery = (trusted*(old<1.5)*F.softplus(.25-current)).mean()
        loss = loss+ramp*(paired*noise+repair*recovery)
    return loss,torch.stack((loss,wave,base,anchor,hidden,spec,soft,guard,correction,boundary,
                             timing,whole,tail)).detach()


def accumulate(net,k,aux,data,reader,transform,side,progress):
    return axial.timing.freq.prior.accumulate(net,k,aux,data,reader,transform,side,progress,
                                              objective_fn=objective)
