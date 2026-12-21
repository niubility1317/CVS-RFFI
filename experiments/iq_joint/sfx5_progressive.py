"""Nested structured pruning on the same deployed O7 student. No dataset switches."""
import torch
from torch import nn
from torch.nn import functional as F

from sfx5_observation import Observer
from iq_inverse import Residual
from panel import SFX5_PROGRESSIVE_ARMS as KEYS
from sfx5_asym import selection
from sample_field import rms
from bindings import forward
from fingerprint_preserve import margin

# Input teacher, pruning depth, paired recognition loss, source sections.
CONFIG = dict(zip(KEYS,(
    ("OMD2",1,False,(0,)),("PKD0",2,False,(1,)),("PKD1",3,False,(2,)),
    ("OMD2",3,False,(0,1,2)),
    ("OMD2",1,True,(0,)),("PKD4",2,True,(1,)),("PKD5",3,True,(2,)),
    ("OMD2",3,True,(0,1,2)),("OMD2",3,False,())),strict=True))


def pairs(net,depth):
    timing = net.base.base.shift
    yield timing,2,4,(64,32,16)[depth-1],1
    for block in net.edit[1:4]:
        yield block,"gate","out",(48,32,16)[depth-1],2
    for name,block in net.named_modules():
        if not isinstance(block,Residual):
            continue
        level = 1 if name.startswith("base.context.") else 2 if name.startswith("base.path.") else 3
        if level<=depth and block.op[2].out_channels==block.op[2].in_channels:
            yield block.op,2,5,block.op[2].out_channels//2,9


def layer(block,k):
    return block[k] if isinstance(k,int) else getattr(block,k)


@torch.no_grad()
def moments(net,depth,source):
    track,handles = [],[]
    def observe(i):
        def record(layer,args):
            x = args[0]
            if isinstance(layer,nn.Conv1d):
                x = x.transpose(1,2)
            x = x.flatten(0,-2)
            x = F.pad(x[::max(1,len(x)//4096)],(0,1),value=1.)
            gram = (x.T@x).double()
            track[i] = gram if track[i] is None else track[i]+gram
        return record
    try:
        for i,(block,_,end,_,_) in enumerate(pairs(net,depth)):
            track.append(None)
            handles.append(layer(block,end).register_forward_pre_hook(observe(i)))
        for x in source:
            net(x)
    finally:
        for h in handles:
            h.remove()
    if any(v is None or not v.isfinite().all() for v in track):
        raise ValueError("Incomplete calibration")
    return [v.cpu() for v in track]


@torch.no_grad()
def reduce(net,depth,stats=None):
    specs = list(pairs(net,depth))
    if stats is not None and len(stats)!=len(specs):
        raise ValueError("Unexpected parent depth")
    for i,(block,start,end,width,kind) in enumerate(specs):
        a,b = layer(block,start),layer(block,end)
        matrix = b.weight.flatten(1)
        ids,proj = selection(None if stats is None else stats[i],matrix,width,kind)
        if kind==9:
            first = nn.Conv1d(a.in_channels,width,a.kernel_size,a.stride,a.padding,a.dilation,a.groups)
            last = nn.Conv1d(width,b.out_channels,1)
            norm = nn.GroupNorm(4,width,eps=block[3].eps)
            norm.weight.copy_(block[3].weight[ids])
            norm.bias.copy_(block[3].bias[ids])
            block[3] = norm
        else:
            if kind==2:
                ids = torch.cat((ids,ids+matrix.size(1)))
            first = nn.Linear(a.in_features,len(ids))
            last = nn.Linear(width,b.out_features)
        first.weight.copy_(a.weight[ids])
        first.bias.copy_(a.bias[ids])
        last.weight.copy_(proj[:,:-1].reshape_as(last.weight))
        last.bias.copy_(b.bias+proj[:,-1])
        if kind==2:
            block.gate,block.out = first,last
        else:
            block[start],block[end] = first,last
    return net.eval().requires_grad_(False)


def skeleton(k):
    return reduce(Observer("OMD2"),CONFIG[k][1])


def trainable(net):
    net.requires_grad_(False)
    # Preserve the original FFT and measurement equations, train pruned units and edit heads.
    for unit in net.modules():
        if isinstance(unit,Residual) and unit.op[2].in_channels>unit.op[2].out_channels:
            unit.op[2:].requires_grad_(True)
    net.base.base.shift.requires_grad_(True)
    net.edit.requires_grad_(True)
    net.corrections.requires_grad_(True)
    return [p for p in net.parameters() if p.requires_grad]


def objective(student,teacher,side,reader,transform,y,x,original):
    with torch.no_grad():
        before,z0,_,h0 = teacher.details(y)
    after,z,_,h = student.details(y)
    scale = rms(before)
    def error(s,t):
        return torch.log1p(400*((s-t)/scale).abs().square().mean(1)).mean()
    wave = error(after,before)
    base = error(z,z0)
    root = error(after,original)
    features = F.smooth_l1_loss(h,h0)
    margin_loss = injury = wave.new_zeros(())
    if reader is not None:
        def read(signal):
            return forward(reader,transform(signal),side)[0]
        with torch.no_grad():
            confidence,label = read(x).softmax(1).max(1)
            old = margin(read(before),label)
            ref = margin(read(original),label)
            p,q = (old[:12]>0).chunk(2)
            weight = confidence*(1+F.pad((p!=q).float().repeat(2),(0,1)))
            floor = torch.maximum(ref,old).clamp(0,2)
        new = margin(read(after),label)
        margin_loss = (weight*F.softplus(-new)).mean()
        injury = (confidence*(floor>0)*F.relu(floor-new-.02)).mean()
    total = wave+.5*base+.35*root+.15*features+.25*margin_loss+.2*injury
    return total,torch.stack((total,wave,base,root,features,margin_loss,injury)).detach()
