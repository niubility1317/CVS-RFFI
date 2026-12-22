"""Intermediate RCA5 model retaining the original rank-24 folded decision."""
import copy

import torch
from torch import nn
from torch.nn import functional as F

import rca5_bridge as bridge
import signed_risk
from panel import DECISION_BRIDGE_ARMS as KEYS
from sample_field import rms

CONFIG = dict(zip(KEYS,(
    (cut,loss,gain)
    for cut in ("nre","edited")
    for loss in ("mean","active")
    for gain in (.35,.7,1.)
),strict=True))
NAMES = ("total","wave","hidden","active_fraction","gradient")


@torch.no_grad()
def teacher_risk(teacher,y,nre):
    parent = teacher.base.parent
    proposals = parent.library.from_baseline(y,nre)
    return signed_risk.choose(parent.key,*parent.score_proposals(*proposals))[0]


class DecisionBridge(bridge.Bridge):
    def __init__(self,key,n,teacher=None):
        cut,_,gain = CONFIG[key]
        if teacher is None:
            teacher = bridge.build("RCA5","ECA3",n)
        super().__init__("BRG0" if cut=="nre" else "BRG3",n,teacher)
        self.decision = copy.deepcopy(teacher.base)
        # Only the physical transform is used by CompactBase.from_parent.
        del self.decision.parent.library.base,self.decision.parent.library.heads,self.decision.parent.head
        self.proj = copy.deepcopy(teacher.proj)
        self.decision.requires_grad_(False)
        self.proj.requires_grad_(False)
        self.response_scale = gain

    def apply_decision(self,y,z):
        z,a,h,iq = self.decision.from_parent(y,z)
        parts = self.decision.design((z,a,h,self.proj(iq)))
        return self.decision.apply_head(parts)[0]

    def finish(self,y,data):
        pre,hidden = self.proposal(y,data)
        # Shrink only the predicted change from the retained prefix.
        risk = torch.lerp(data[self.cut],pre,self.response_scale)
        before = self.apply_decision(y,risk)
        return self.field(y,before),before,hidden


def objective(net,style,aux,data):
    # Supervise the removed SRK operator before passing into the original PDV.
    # The three deployment gains in a family share one fit of the unscaled target.
    z,h = net.proposal(data["y"],data)
    scale = rms(data["nre"])
    err = ((z-data["risk"])/scale).abs().square().mean(1)
    active = ((data["risk"]-data["nre"])/scale).abs().square().mean(1)>1.e-10
    weight = 1.+3.*active.float() if style=="active" else torch.ones_like(err)
    wave = (weight*err).mean()/weight.mean()+.25*err[-2:].mean()
    hidden = F.smooth_l1_loss(aux(h.reshape(len(h),16,-1,64).mean(2)),data["features"])
    loss = wave+.002*hidden
    return loss,torch.stack((loss,wave,hidden,active.float().mean())).detach()
