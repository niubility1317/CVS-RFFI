"""Conditional activation distillation for the eight SFX5 residual directions."""
from torch import nn
from torch.nn import functional as F
import torch

import signed_risk
import sfx5_guard as first
from pdv_distill import folded_slice, FOLDS
from pdv_shared import av
from panel import SFX5_DIRECTION_ARMS as KEYS
from sfx5_asym import selection


# Native direction hidden width, analysis direction hidden width, sequential fit.
SETTINGS = ((96,96,False),(92,92,True),(80,80,True),(64,64,True),
            (48,48,True),(32,32,True),(16,16,True),(96,48,True),
            (48,96,True),(64,64,False),(32,32,False),(16,16,False))
CONFIG = dict(zip(KEYS,SETTINGS,strict=True))
GROUPS = tuple(KEYS[i:i+3] for i in range(0,len(KEYS),3))


class PadRisk(nn.Module):
    # SRK1 reads only the first three columns of the risk prediction.
    def __init__(self,linear):
        super().__init__()
        self.active = folded_slice(linear,outputs=torch.arange(3)[None].expand(FOLDS,-1))

    def forward(self,x):
        return F.pad(self.active(x),(0,1))


@torch.no_grad()
def inactive(model):
    # Only the TC1 cycle branch discards its clean-RX auxiliary output.
    # The separate CM3 branch still uses it, so it keeps the complete decoder.
    srk = model.base.parent
    decoder = srk.library.base.base.tc.prior.cycle.decode
    old = decoder[-1]
    cut = nn.Conv2d(old.in_channels,32,1)
    cut.weight.copy_(old.weight[:32])
    cut.bias.copy_(old.bias[:32])
    decoder[-1] = nn.Sequential(cut,nn.ConstantPad3d((0,0,0,0,0,8),0.))
    srk.head.read[2] = PadRisk(srk.head.read[2])
    return model


def prefix(net,y):
    return net.base.parent.library.base.baseline(y)


def finish(net,z,y):
    srk = net.base.parent
    proposals = srk.library.from_baseline(y,z)
    prior = signed_risk.choose(srk.key,*srk.score_proposals(*proposals))[0]
    return first.finish(net,net.base.from_parent(y,prior),y)


def stem(head,obs,prior):
    b,s = obs.shape[:2]
    t = torch.cat((obs,prior),2).reshape(b,s,4,16,16).transpose(2,3).flatten(3)
    return head.embed(t)+head.position+head.views[:,:s]


@torch.no_grad()
def replace(block,width,gram=None,target=None):
    a,b = block.mix[0],block.mix[2]
    if width==b.in_features:
        return
    ids,proj = selection(gram,b.weight,width,1)
    # Local regression uses the old output. Sequential regression also corrects
    # propagation error carried into this block by earlier pruned residuals.
    if target is not None:
        keep = torch.cat((ids,ids.new_tensor([b.in_features])))
        scale = gram.diagonal()[:-1].mean().clamp_min(1.e-9)*.0001
        lhs = gram[keep][:,keep]+scale*torch.eye(width+1,dtype=gram.dtype,device=gram.device)
        proj = torch.linalg.solve(lhs,target[keep]+scale*proj.T.double()).T.to(b.weight)
    else:
        proj[:,-1].add_(b.bias)
    first_layer = nn.Linear(a.in_features,width,device=a.weight.device)
    last_layer = nn.Linear(width,b.out_features,device=a.weight.device)
    first_layer.weight.copy_(a.weight[ids])
    first_layer.bias.copy_(a.bias[ids])
    last_layer.weight.copy_(proj[:,:-1])
    last_layer.bias.copy_(proj[:,-1])
    block.mix[0],block.mix[2] = first_layer,last_layer


@torch.no_grad()
def align(head,width,obs,prior,sequential):
    # Compute moments on bounded slices. Identical row positions are used for
    # teacher and student activations and the hidden width never depends on n.
    start = torch.cat([stem(head,x,y) for x,y in zip(obs.split(32),prior.split(32),strict=True)])
    h = true = start
    losses = []
    for block in head.blocks[:4]:
        records = []
        def record(module,args):
            records.append(args[0])
        hparts,trueparts = [],[]
        gram = h.new_zeros((97,97),dtype=torch.float64)
        cross = h.new_zeros((97,96),dtype=torch.float64)
        for x,z in zip(h.split(32),true.split(32),strict=True):
            t = block(z)
            trueparts.append(t)
            hook = block.mix[2].register_forward_pre_hook(record)
            try:
                block(x)
            finally:
                hook.remove()
            u = records.pop().reshape(-1,96)
            stride = max(1,len(u)//2048)
            f = F.pad(u[::stride],(0,1),value=1.)
            gram += (f.T@f).double()
            if sequential:
                cross += (f.T@(t-x).reshape(-1,96)[::stride]).double()
        replace(block,width,gram,cross if sequential else None)
        for x in h.split(32):
            hparts.append(block(x))
        h,true = torch.cat(hparts),torch.cat(trueparts)
        losses.append(float((h-true).square().mean()/true.square().mean().clamp_min(1.e-9)))
        del hparts,trueparts
    return losses


@torch.no_grad()
def pack(model,key):
    width,spectral,_ = CONFIG[key]
    for i,head in enumerate(model.base.parent.library.heads):
        for block in head.blocks[:4]:
            replace(block,width if i<2 else spectral)
    return model.eval().requires_grad_(False)


def build(parent_key,key,n):
    return pack(inactive(first.skeleton(parent_key,n)),key)


@torch.no_grad()
def distill(model,key,y,z):
    width,spectral,seq = CONFIG[key]
    lib = model.base.parent.library
    raw,prior = lib.dsp(y/av.rms(y)),lib.dsp(z)
    native = av.pack(y/av.rms(y)),av.pack(z/av.rms(z))
    history = []
    for i,head in enumerate(lib.heads):
        w = width if i<2 else spectral
        if w==96:
            history.append([0.]*4)
        else:
            a,b = native if i<2 else (raw,prior)
            history.append(align(head,w,a,b,seq))
    if not torch.tensor(history).isfinite().all():
        raise FloatingPointError("Nonfinite hidden alignment")
    model.eval().requires_grad_(False)
    return history
