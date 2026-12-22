"""An intermediate RCA5 student with one retained prefix and a shared terminal editor."""
import copy

import torch
from torch import nn
from torch.nn import functional as F

import bindings as b
from dcr4_rank import build
from fingerprint_preserve import margin
from iq_inverse import delay,gradient
from lcd6_shared import anchor,decode,retain
from panel import RCA_BRIDGE_ARMS as KEYS
from sample_field import rms,detail_input,UNITS
from sfx5_mobile import Mix
from tca_compact import logits_kd
from twin_residual import tokens


CONFIG = dict(zip(KEYS,(
    (cut,style) for cut in ("nre","edited","tc","cycle")
    for style in ("wave","response","protect")
),strict=True))
NAMES = ("total","wave","precursor","hidden","response","protect","gradient")


@torch.no_grad()
def taps(y,prior,value=None,edit=None,sensor=None):
    # Identical to the prefix consumed by RCA5. Stop before discarded modules.
    if value is None:
        a,cp,_,logits,_ = retain(prior,y)
        return dict(base=a,cp=cp,logits=logits,cycle=a+cp)
    a,terms,w,logits,state = prior.represent(y,details=True)
    cp = terms[:,0]
    z = anchor(value,prior.coef,y,a,terms,w,logits,state)
    result = dict(base=a,cp=cp,logits=logits,cycle=a+cp,tc=z)
    if edit is not None:
        from branch_impact import orientation
        h = edit.encode(y,a,cp,logits,state)
        changes,v = edit.edit(h,y,a,z)
        p = orientation(y,z)[0]
        fused = z+(1.-p)*changes[:,0]+p*changes[:,1]
        result.update(edited=fused,features=v.reshape(len(y),16,-1,128).mean(2))
        if sensor is not None:
            _,delta = sensor(detail_input(y,z,fused,True))
            result["nre"] = fused+rms(fused)*delta.mean(0)/UNITS
    return result


@torch.no_grad()
def teacher_taps(teacher,y):
    nre = teacher.base.parent.library.base
    lib = nre.base
    data = taps(y,lib.tc.prior,lib.tc.value,lib.net,nre.head[1])
    # Materialize the same RCA5 ending once to teach both sides of the field.
    def capture(module,args):
        data["precursor"] = args[1]
    hook = teacher.field.register_forward_pre_hook(capture)
    try:
        data["final"] = teacher.finish(data["nre"],y)
    finally:
        hook.remove()
    return data


class Bridge(nn.Module):
    def __init__(self,key,n,teacher=None):
        super().__init__()
        self.n = n
        self.cut = CONFIG[key][0]
        if teacher is None:
            teacher = build("RCA5","ECA3",n)
        nre = teacher.base.parent.library.base
        lib = nre.base
        self.prior = copy.deepcopy(lib.tc.prior)
        if self.cut=="cycle":
            del self.prior.modes,self.prior.wave
            self.value = None
        else:
            self.value = copy.deepcopy(lib.tc.value)
        self.edit = copy.deepcopy(lib.net) if self.cut in ("nre","edited") else None
        self.sensor = copy.deepcopy(nre.head[1]) if self.cut=="nre" else None
        self.field = copy.deepcopy(teacher.field)
        self.eval().requires_grad_(False)
        self.trunk = nn.Sequential(nn.Linear(8*32+3,64),Mix(1),Mix(4),Mix(8),Mix(1),nn.LayerNorm(64))
        self.output = nn.Linear(64,32)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.gain = {"nre":.025,"edited":.035,"tc":.05,"cycle":.15}[self.cut]

    def prefix(self,y):
        return taps(y,self.prior,self.value,self.edit,self.sensor)

    def proposal(self,y,data):
        x,a,cp = data[self.cut],data["base"],data["cp"]
        scale = rms(x)
        raw = y/rms(y)
        p = data["logits"].softmax(1)
        aligned = raw+p[:,2:]*(delay(raw,-24)-raw)
        u = x/scale
        stack = torch.stack((u,a/scale,raw,aligned,aligned-u,cp/scale,(x-a)/scale,gradient(u)),1)
        h = tokens(stack)
        hidden = self.trunk(torch.cat((h,p[:,None].expand(-1,h.size(1),-1)),2))
        delta = self.gain*scale*decode(self.output(hidden),1)[:,0]
        return x+delta,hidden

    def finish(self,y,data):
        before,hidden = self.proposal(y,data)
        return self.field(y,before),before,hidden

    def forward(self,y):
        if y.dtype!=torch.complex64 or y.ndim!=2 or y.size(1)!=self.n:
            raise ValueError("Expected native single-packet IQ")
        return self.finish(y,self.prefix(y))[0]


def objective(net,style,aux,data,reader,transform,side,progress):
    out,pre,h = net.finish(data["y"],data)
    scale = rms(data["final"])
    def discrepancy(x,t):
        return ((x-t)/scale).abs().square().mean(1)
    e = discrepancy(out,data["final"])
    wave = e.mean()+.25*e[-2:].mean()
    precursor = discrepancy(pre,data["precursor"]).mean()
    feat = aux(h.reshape(len(h),16,-1,64).mean(2))
    hidden = F.smooth_l1_loss(feat,data["features"])
    loss = wave+.5*precursor+.002*hidden
    response = risk = loss.new_zeros(())
    if style!="wave":
        scores,f = b.forward(reader,transform(out),side)
        target = data["teacher_scores"]
        kd = logits_kd(scores,target)
        hint = 1-F.cosine_similarity(f.flatten(1),data["teacher_feature"],dim=1)
        response = (kd+.5*hint).mean()
        ramp = min(1.,progress/.3)
        loss = loss+.012*ramp*response
        if style=="protect":
            trust,label = data["clean_scores"].softmax(1).max(1)
            old = margin(target,label)
            current = margin(scores,label)
            deficit = F.relu(old.clamp(0.,1.5)-current-.03)
            loss_guard = (old>0)*deficit
            weak = (old<1.)*F.softplus(-current)
            risk = ((trust>=.9)*trust*(loss_guard+.2*weak)).mean()
            loss = loss+.003*ramp*risk
    return loss,torch.stack((loss,wave,precursor,hidden,response,risk)).detach()
