"""Use the same saved source views as N2. Protect differences between original packets."""
import torch
from torch.nn import functional as F
from many import Many
from panel import SCREEN_ARMS as ARMS

RUN = "20261215-phase1-iq-screen-wisig-lora-m6-r18"


def model(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return Many("N4" if arm=="H2" else "N5")


def differential_loss(features, reference):
    # Two halves share simulator conditions but contain different physical packets.
    a,b = F.normalize(features,dim=1).chunk(2)
    x,y = F.normalize(reference.detach(),dim=1).chunk(2)
    residual = ((a-b)-(x-y)).square().sum(1)
    scale = (x-y).square().sum(1)+.25
    # Adjacent entries in each half are two independent observations of the same packet.
    per_pair = (residual / scale).reshape(-1,2)
    return .5*(per_pair.mean()+per_pair.amax(1).mean())
