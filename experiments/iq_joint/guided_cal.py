"""Matched PAMF guidance and continuous multiscale correction of frozen N5 features."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import bindings as b
from calibration import Calibration, evidence, combine
from fit import guide
from iq_inverse import power
from panel import GUIDED_ARMS as ARMS
from calibration_data import selected_ids
from many import extra_bank

RUN = "20261215-phase1-iq-guided-cal-wisig-lora-m16-r23"
SEED = 2026121591
STEPS = 3584
BATCH = {"wisig":64,"lora":16}


class Head(nn.Module):
    def __init__(self,arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.multiscale = ARMS.index(arm)>=4
        self.core = Calibration("V3")
        if self.multiscale:
            self.detail = nn.Sequential(nn.Conv1d(48,48,1),nn.SiLU(),nn.Conv1d(48,4,3,padding=1))
            nn.init.zeros_(self.detail[-1].weight)
            nn.init.zeros_(self.detail[-1].bias)

    def forward(self,z,a,second,f):
        if not self.multiscale:
            return combine(z,a,second,self.core(f))
        # Short context, wider local neighbourhood and whole-packet moments.
        m = torch.cat((f,F.avg_pool1d(f,3,1,1,count_include_pad=False),
                       f.mean(2,True).expand_as(f)),1)
        raw = self.core.layers(f) + self.detail(m)
        r,i,u,v = (.5*F.interpolate(raw,size=z.size(1),mode="linear",align_corners=False).tanh()).unbind(1)
        return z+torch.complex(r,i)*a+torch.complex(u,v)*second


def components(parent,y):
    z,_,_,(base,left,right) = parent.training_parts(y)
    a,second = left-base,right-base
    return z,a,second,evidence(y,base,a,second)


class Guided(nn.Module):
    def __init__(self,parent,head):
        super().__init__()
        self.parent,self.head = parent,head

    def forward(self,y,*,omit=""):
        if omit=="calibration":
            return self.parent(y)
        if omit not in ("","full"):
            raise ValueError(omit)
        return self.head(*components(self.parent,y))


def objective(arm,parent,head,reader,project,side,x,y,s):
    idx = ARMS.index(arm)%4
    with torch.no_grad():
        parts = components(parent,y)
        z = parts[0]
        clean = project(x)
        t,h0 = b.forward(reader,clean,side)
        conf,label = t.softmax(1).max(1)
        keep = conf>=.95
        if idx>=2:
            prev,_ = b.forward(reader,project(z),side)
            base = prev.log_softmax(1).gather(1,label[:,None]).squeeze(1)
    fixed = head(*parts)
    feats = project(fixed)
    pred,h = b.forward(reader,feats,side)
    teacher = guide(pred,h,t,h0)
    hard = (F.cross_entropy(pred,label,reduction="none")*keep).mean()
    target = x if side=="wisig" else s
    denom = power(target-z).mean(1)+1e-4
    edit = (power(fixed-z).mean(1)/denom).mean()
    loss = .26*teacher + .08*hard + .10*F.smooth_l1_loss(feats,clean) + .05*edit
    if idx%2:
        loss = loss + .25*(power(fixed-target).mean(1)/denom).mean()
    if idx>=2:
        now = pred.log_softmax(1).gather(1,label[:,None]).squeeze(1)
        loss = loss + .12*(F.relu(base-now)*keep).mean()
    return loss,keep


def batches(side,bank):
    nL,nU = b.ROLES[side]
    ids = selected_ids(side,nL,nU-300)
    extra = extra_bank(side,len(bank))
    pos = np.arange(len(ids)*14)
    rng = np.random.default_rng(SEED)
    batch = BATCH[side]
    for _ in range(STEPS*batch//len(pos)):
        for selected in rng.permutation(pos).reshape(-1,batch):
            k = selected//14
            packet = ids[k]
            kind = selected%14
            x = bank[packet,0]
            signal = np.empty((batch,2,b.N[side]),np.complex64)
            old = kind<2
            new = (kind>=2)&(kind<12)
            clean = kind>=12
            signal[old] = bank[packet[old,None],1+2*kind[old,None]+np.arange(2)]
            signal[new] = extra[packet[new],kind[new]//2-1,kind[new]%2]
            signal[clean] = x[clean,None]
            yield b.tensor(x),b.tensor(signal[:,0]),b.tensor(signal[:,1]),torch.tensor((k>=512).tolist(),device="cuda")
