"""Deployment-only readout of frozen PAMF time and PA activations. No class head or source state."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from experiments.pamf_phase2_practical.fast_transfer import to_tensor,to_numpy

ARMS=('pamf_metric','pamf_open')
WIDTH=64
CHANNELS=136


def crop(grid,delayed):
    if grid.ndim!=3 or grid.shape[1:]!=(CHANNELS,64):
        raise ValueError('Expected C8 mean of 72 time and 64 PA feature maps')
    start=16 if delayed else 10
    return grid[:,:,start:start+45]


class Fingerprint(nn.Module):
    """New trainable lower-level temporal path, independent of the original identity output."""
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(
            nn.Conv1d(CHANNELS,48,1,bias=False),nn.GroupNorm(6,48),nn.SiLU(),
            nn.Conv1d(48,48,5,padding=2,groups=48,bias=False),
            nn.Conv1d(48,48,1,bias=False),nn.GroupNorm(6,48),nn.SiLU())
        self.embed=nn.Linear(96,WIDTH,bias=False)

    def forward(self,x):
        y=self.layers(x)
        stats=torch.cat((y.mean(-1),y.var(-1,unbiased=False).add(1.e-6).sqrt()),dim=1)
        return F.normalize(self.embed(stats),dim=1,eps=1.e-8)


def export(net,path):
    params=dict(net.named_parameters())
    if set(net.state_dict())!=set(params):
        raise ValueError('Only learned feature parameters may leave ground training')
    with Path(path).open('xb') as f:
        np.savez(f,**{name:to_numpy(value,np.float32) for name,value in params.items()})


def load(path,device):
    net=Fingerprint()
    with np.load(path,allow_pickle=False) as f:
        if set(f.files)!=set(net.state_dict()):
            raise ValueError('Unexpected non-parameter payload')
        tensors={}
        for name,weight in net.named_parameters():
            a=f[name]
            if a.dtype!=np.float32 or a.shape!=tuple(weight.shape) or not np.isfinite(a).all():
                raise ValueError('Invalid frozen PAMF feature parameters')
            tensors[name]=to_tensor(a,'cpu',np.float32)
    net.load_state_dict(tensors,strict=True)
    return net.to(device).eval().requires_grad_(False)


BATCH=64


@torch.no_grad()
def traces(reader,x,delayed,device,*,compare=False):
    # Hooks observe existing layers. The exact default-head output is checked again after freezing.
    from experiments.pamf_phase2_practical.io import require
    a,b=[],[]
    net=reader.core.id_backbone
    ha=net.t1.register_forward_hook(lambda m,i,o:a.append(o))
    hb=net.pa_b2.register_forward_hook(lambda m,i,o:b.append(o))
    grids=[]
    logits=[]
    try:
        from experiments.pamf_phase2_practical.phase_orbit import rotate_eighth
        for start in range(0,len(x),BATCH):
            iq=x[start:start+BATCH]
            for j in range(8):
                feat=reader.features(to_tensor(rotate_eighth(iq,j),device,np.float32))
                if compare and j==0:
                    logits.append(reader.classify_features(feat))
            require(len(a)==len(b)==8,'Wrong PAMF activation count')
            grid=torch.cat((torch.stack(a).mean(0),torch.stack(b).mean(0)),dim=1)
            grids.append(crop(grid,delayed).contiguous())
            a.clear()
            b.clear()
    finally:
        ha.remove()
        hb.remove()
    if compare:
        original=[]
        for start in range(0,len(x),BATCH):
            z=reader.features(to_tensor(x[start:start+BATCH],device,np.float32))
            original.append(reader.classify_features(z))
        require(torch.equal(torch.cat(original),torch.cat(logits)),'Default head output changed')
    result=torch.cat(grids)
    require(bool(torch.isfinite(result).all()),'Nonfinite phase-averaged input')
    return result
