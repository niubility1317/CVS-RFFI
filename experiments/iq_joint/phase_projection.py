"""Finite phase-group projection of a single frozen complex recovery map."""
import torch
from torch import nn
from panel import PHASE_PROJECTION_ARMS as KEYS

PARENTS = ("PGT2","BTL1")
CONFIG = dict(zip(KEYS,((parent,n) for parent in PARENTS for n in (2,4)),strict=True))


def group_keys(i):
    if i not in (0,1):
        raise ValueError("Unknown frozen parent")
    return KEYS[2*i:2*i+2]


def phases(backbone,y,count):
    if count not in (2,4):
        raise ValueError("Only two or four rotations")
    if y.ndim!=2 or y.size(1) not in (256,8192) or y.dtype!=torch.complex64:
        raise ValueError("Expected native complex IQ")
    # Return each estimate in the original packet coordinates, before averaging.
    wave = torch.cat((y,-y)) if count==2 else torch.cat((y,-y,1j*y,-1j*y))
    block = 48 if y.size(1)==8192 else 512
    z = torch.cat([backbone(t) for t in wave.split(block)]).chunk(count)
    terms = (z[0],-z[1]) if count==2 else (z[0],-z[1],-1j*z[2],1j*z[3])
    return torch.stack(terms,1)


class Recovery(nn.Module):
    def __init__(self,key,backbone,n):
        super().__init__()
        self.n,self.key,self.backbone = n,key,backbone
        self.parent,self.count = CONFIG[key]

    def forward(self,y):
        if y.ndim!=2 or y.size(1)!=self.n:
            raise ValueError("Wrong packet length")
        return phases(self.backbone,y,self.count).mean(1)


@torch.no_grad()
def grouped(models,y):
    first = next(iter(models.values()))
    if any(m.parent!=first.parent or m.key!=k for k,m in models.items()):
        raise ValueError("A rotation group must use one fixed parent")
    terms = phases(first.backbone,y,max(m.count for m in models.values()))
    return {k:terms[:,:m.count].mean(1) for k,m in models.items()}
