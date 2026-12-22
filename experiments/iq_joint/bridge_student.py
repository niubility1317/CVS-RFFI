"""Final structural distillation stage from one qualified RCA5 bridge."""
import copy

import torch
from torch import nn
from torch.nn import functional as F

import bindings as b
from panel import BRIDGE_STUDENT_ARMS as KEYS
from rca5_bridge import Bridge
from btf23_transfer import Transfer
from sample_field import rms
from sfx5_mobile import phase_fit
from tca_compact import logits_kd
from twc_periodic import spectrum
import twc_shared_axial as axial

PARENT = "BTR1"
CONFIG = dict(zip(KEYS,(
    (part,style)
    for part in ("direct","field","editor","wide")
    for style in ("signal","protect","paired","routes","both","rescue")
),strict=True))
NAMES = ("total","output","observation","anchor","precursor","hidden","spectrum",
         "soft","protect","noise","timing","aligned","tail","timing_agreement","cycle","routes","rescue","gradient")


class Student(nn.Module):
    def __init__(self,key,n,teacher=None):
        super().__init__()
        self.n = n
        self.part = CONFIG[key][0]
        # This selects a construction recipe only. No previous student is loaded.
        self.core = axial.SharedAxial("RAX0" if self.part=="wide" else "RAX6",n,
                                     None if teacher is None else teacher.prior)
        if teacher is None and self.part!="direct":
            teacher = Transfer(PARENT,n)
        if self.part!="direct":
            self.field = copy.deepcopy(teacher.field).requires_grad_(False)
        if self.part=="editor":
            self.trunk = copy.deepcopy(teacher.trunk).requires_grad_(False)
            self.output = copy.deepcopy(teacher.output).requires_grad_(False)
            self.gain = teacher.gain
            self.cut = teacher.cut
            self.response_scale = teacher.response_scale
            self.phase_delta = nn.Linear(64,8)
            self.mode = nn.Linear(64,3)
            nn.init.zeros_(self.phase_delta.weight)
            nn.init.zeros_(self.phase_delta.bias)

    def finish(self,y,initial,logits):
        estimate,obs,z,edits,h = self.core.details(y,initial,logits)
        extra = None
        if self.part=="editor":
            u = self.phase_delta(h).reshape(len(y),-1,2)
            cp = rms(obs)*torch.complex(u[:,:,0],u[:,:,1])
            code = self.mode(h.mean(1))
            hints = {"base":obs,"cp":cp,"logits":code,self.cut:estimate}
            proposal,_ = Bridge.proposal(self,y,hints)
            before = torch.lerp(estimate,proposal,self.response_scale)
            extra = cp,code
        else:
            before = estimate
        out = before if self.part=="direct" else self.field(y,before)
        return out,obs,z,before,h,extra,edits

    def forward(self,y):
        if y.ndim!=2 or y.size(1)!=self.n or y.dtype!=torch.complex64:
            raise ValueError("Wrong native packet geometry")
        return self.finish(y,*self.core.observe(y))[0]


def groups(net):
    early,late = axial.groups(net.core)
    if net.part=="editor":
        late += list(net.phase_delta.parameters())+list(net.mode.parameters())
    return early,late


def objective(net,key,aux,data,reader,transform,side,progress):
    y = data["y"]
    raw,logit = net.core.align_wave(y)
    inp = axial.timing.teaching_inputs(data,raw,logit,progress)
    out,obs,z,before,h,extra,edits = net.finish(y,*inp)
    target = data["final"]
    scale = rms(target)
    def distance(x,t):
        return ((x-phase_fit(t,x))/scale).abs().square().mean(1)
    error = distance(out,target)
    wave = error.mean()+.3*error[-2:].mean()
    base = distance(obs,data["observation"]).mean()
    style = CONFIG[key][1]
    split = style in ("routes","both","rescue")
    anchor = distance(z,data["tc"] if split else data["anchor"]).mean()
    routes = wave.new_zeros(())
    if split:
        turn = (z.detach()*data["tc"].conj()).mean(1,True)
        target_edits = data["changes"]*(turn/turn.abs().clamp_min(1.e-8))[:,None]
        routes = ((edits-target_edits).abs().square().mean((1,2))/
                  (target_edits.abs().square().mean((1,2))+(.008*scale.flatten()).square())).mean()
    pre = distance(before,data["before"]).mean()
    hidden = F.smooth_l1_loss(aux(h.reshape(len(h),16,-1,64).mean(2)),data["features"])
    def profile(x):
        return (spectrum(x/scale).abs()+.025).log()
    spec = F.smooth_l1_loss(profile(out),profile(target))
    scores,feature = b.forward(reader,transform(out),side)
    kd = logits_kd(scores,data["teacher_scores"])
    hint = 1-F.cosine_similarity(feature.flatten(1),data["teacher_feature"],dim=1)
    soft = (kd+.5*hint).mean()
    guard,noise = axial.protection(scores,data["clean_scores"],data["teacher_scores"])
    timing = F.kl_div(logit.log_softmax(1),data["logit"].softmax(1),reduction="batchmean")
    early = ((raw-data["initial"])/rms(y)).abs().square()
    whole,tail = early.mean(),early[:,-24:].mean()
    agreement = (logit.argmax(1)==data["logit"].argmax(1)).float().mean()
    cycle = wave.new_zeros(())
    if extra is not None:
        cp,mode = extra
        cycle = ((cp-data["cp"])/scale).abs().square().mean()+.05*F.kl_div(
            mode.log_softmax(1),data["cycle_logits"].softmax(1),reduction="batchmean")
    loss = (wave+.4*base+.4*anchor+.04*hidden+.08*spec+.012*min(1.,progress/.35)*soft
            +(.3 if progress<.1 else .12)*timing+.3*whole+.06*tail+.1*cycle)
    if net.part!="direct":
        loss = loss+.25*pre
    loss = loss+.01*routes
    ramp = min(1.,max(0.,(progress-.25)/.25))
    if style not in ("signal","routes"):
        loss = loss+.016*ramp*guard
    if style in ("paired","both","rescue"):
        loss = loss+.008*ramp*noise
    rescue = wave.new_zeros(())
    if style=="rescue":
        # The clean counterpart supplies soft supervision only for unstable
        # predictions on two noise draws from the same physical source packet.
        conf,label = data["clean_scores"].softmax(1).max(1)
        old = axial.margin(data["teacher_scores"],label)
        a,c = (old[:-2]>0).chunk(2)
        unstable = F.pad((a!=c).float().repeat(2),(0,2))
        weights = (conf>=.9)*conf*(.25*(old<.5).float()+unstable)
        rescue = (weights*logits_kd(scores,data["clean_scores"])).mean()
        loss = loss+.008*ramp*rescue
    return loss,torch.stack((loss,wave,base,anchor,pre,hidden,spec,soft,guard,noise,
                             timing,whole,tail,agreement,cycle,routes,rescue)).detach()


def accumulate(net,key,aux,data,reader,transform,side,progress):
    return axial.timing.freq.prior.accumulate(net,key,aux,data,reader,transform,side,progress,
                                              objective_fn=objective)
