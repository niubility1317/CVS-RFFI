"""One extra BTL1 evaluation, with a local agreement gate on complex updates."""
import torch
import cycle_blend as cmx
from odd_probe import tangent, PARENT, SEED, rms
from noise_extrapolation import agreement
from panel import CONSENSUS_BIAS_ARMS as KEYS

CYCLE = "20261227-phase1-iq-cycleblend-wisig-lora-m8-r01"
CONFIG = dict(zip(KEYS,((False,False),(False,True),(True,False),(True,True)),strict=True))


def group_keys(i):
    if i!=0:
        raise ValueError("One frozen parent")
    return KEYS


def evaluate(z,anchor,second,keys):
    scale = rms(z)
    u = z/scale
    drift = tangent(u,second/rms(second)-u,True)
    first = scale*drift/(1.+(rms(drift)/.02).square()).sqrt()
    change = tangent(z,anchor-z,True)
    confidence = agreement(first,change,scale)
    results = {}
    for k in keys:
        average,gate = CONFIG[k]
        step = .5*(first+change) if average else first
        if gate:
            step = tangent(z,confidence*step,True)
        step = step*(.02*scale/rms(step)).clamp_max(1.)
        results[k] = anchor+step
    return first,confidence,results


def measure(net,y,keys):
    z,period,noise,w,sigma = cmx.measure(net,y)
    anchor = cmx.blend("CMX3",z,period,noise,w)
    first,confidence,outputs = evaluate(z,anchor,net.backbone(z),keys)
    return z,first,confidence,sigma,outputs


class Recovery(cmx.Recovery):
    def __init__(self,key,backbone,n):
        if key not in KEYS:
            raise ValueError("Invalid displacement arm")
        super().__init__("CMX3",backbone,n)
        self.key = key

    def forward(self,y):
        return measure(self,y,(self.key,))[-1][self.key]


@torch.no_grad()
def grouped(models,y):
    return measure(next(iter(models.values())),y,tuple(models))[-1]
