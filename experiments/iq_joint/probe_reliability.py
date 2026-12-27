"""Probe-mean reliability and directional contraction of the cyclic field."""
import torch
import cycle_blend as cmx
from odd_probe import PARENT, SEED, rms
from panel import RELIABILITY_ARMS as KEYS

CYCLE = "20261227-phase1-iq-cycleblend-wisig-lora-m8-r01"
CONFIG = dict(zip(KEYS,((False,1.),(False,.5),(True,1.),(True,.5)),strict=True))


def group_keys(i):
    if i!=0:
        raise ValueError("One frozen parent")
    return KEYS


def reliability(weight):
    return 2.*weight/(1.+weight)


def evaluate(period,terms,keys):
    z,step,weight,sigma,raw,odd = terms
    scale = rms(z)
    corrected = reliability(weight)
    w = cmx.coherence(z)
    # Apply the same native-cycle Gram operator to the periodic estimate.
    stable = scale*cmx.odd_probe.contract(period/scale,odd)
    noise = {}
    results = {}
    for k in keys:
        adjust,fraction = CONFIG[k]
        if adjust not in noise:
            args = (z,step,corrected,sigma,-corrected*step/scale,odd) if adjust else terms
            noise[adjust] = cmx.odd_probe.evaluate(args,("OPR3",))["OPR3"]
        period_out = period+fraction*(stable-period)
        results[k] = cmx.blend("CMX3",z,period_out,noise[adjust],w)
    return results


def measure(net,y,keys):
    if y.ndim!=2 or y.dtype!=torch.complex64 or y.size(1)!=net.n:
        raise ValueError("Expected native single-packet IQ")
    data = cmx.cycle_field.parts(net.backbone,y)
    z = data[-1]
    terms = cmx.odd_probe.probe(net.backbone,y,net.vectors,anchor=z)
    return z,terms[1],terms[2],terms[3],evaluate(net.field(data),terms,keys)


class Recovery(cmx.Recovery):
    def __init__(self,key,backbone,n):
        if key not in KEYS:
            raise ValueError("Unknown reliability rule")
        super().__init__("CMX3",backbone,n)
        self.key = key

    def forward(self,y):
        return measure(self,y,(self.key,))[-1][self.key]


@torch.no_grad()
def grouped(models,y):
    return measure(next(iter(models.values())),y,tuple(models))[-1]
