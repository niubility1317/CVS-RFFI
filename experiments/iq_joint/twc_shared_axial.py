"""Tied axial editing and source-only distillation of paired noise responses."""
import torch
from torch import nn
from torch.nn import functional as F

from fingerprint_preserve import margin
from panel import SHARED_AXIAL_ARMS as KEYS
import twc_timing as timing


# Width of slow path, width of its input/output, visits to the same axial pair.
CONFIG = dict(zip(KEYS,(
    (slow,channels,visits,loss)
    for slow,channels,visits in ((48,96,2),(96,96,2),(48,48,2),(48,96,3))
    for loss in ("signal","protect","paired")
),strict=True))
NAMES = timing.NAMES[:-1]+("protection","noise_response","gradient")
groups = timing.groups


class RepeatedAxes(nn.Module):
    """Register one pair exactly once. Separate per-visit affine maps specialize the features."""
    def __init__(self,blocks,visits):
        super().__init__()
        self.axes = blocks[:2]
        self.out = blocks[2:]
        self.adjust = nn.Parameter(torch.zeros(visits-1,2,64,1,1))

    def forward(self,x):
        x = self.axes(x)
        for gain,bias in self.adjust.unbind():
            x = self.axes(x*(1+.5*gain.tanh())+bias)
        return self.out(x)


@torch.no_grad()
def half_context(kernel):
    # The inherited grouped convolutions have four groups of 24. In each group
    # keep the higher-energy 12-channel normalization block and its own affine map.
    enc,dec = kernel.encode,kernel.decode
    strength = enc[0].weight.square().flatten(1).sum(1)+dec[-1].weight.square().flatten(1).sum(1)
    start = strength.reshape(4,2,12).sum(-1).argmax(1)*12
    local = start[:,None]+torch.arange(12)
    keep = (local+24*torch.arange(4)[:,None]).flatten()
    def crop(op,rows=None,cols=None):
        w = op.weight
        if rows is not None:
            w = w[rows]
        if cols is not None:
            w = w[:,cols]
        if isinstance(op,nn.ConvTranspose1d):
            assert rows is not None and cols is None
            op.in_channels = len(rows)
        else:
            op.out_channels = w.shape[0]
            op.in_channels = w.shape[1]*op.groups
            if rows is not None:
                op.bias = nn.Parameter(op.bias[rows].clone())
        op.weight = nn.Parameter(w.contiguous())

    crop(enc[0],rows=keep)
    crop(dec[-1],rows=keep)
    crop(kernel.slow[0],cols=keep)
    # Transpose convolution stores [input,output,kernel], with bias per output.
    up = kernel.up
    up.weight = nn.Parameter(up.weight[:,keep].contiguous())
    up.bias = nn.Parameter(up.bias[keep].clone())
    up.out_channels = len(keep)
    for block in (*enc[1:],*dec[:-1]):
        for norm in (block.op[0],block.op[3]):
            norm.num_groups,norm.num_channels = 4,len(keep)
            norm.weight = nn.Parameter(norm.weight[keep].clone())
            norm.bias = nn.Parameter(norm.bias[keep].clone())
        grouped = block.op[2]
        weights = grouped.weight[keep].reshape(4,12,24,5)
        grouped.weight = nn.Parameter(torch.cat([w[:,i] for w,i in zip(weights,local,strict=True)]))
        grouped.bias = nn.Parameter(grouped.bias[keep].clone())
        grouped.in_channels = grouped.out_channels = len(keep)
        crop(block.op[5],keep,keep)


class SharedAxial(timing.TimingStudent):
    def __init__(self,key,n,source=None):
        slow,channels,visits,_ = CONFIG[key]
        super().__init__("TSD0" if slow==48 else "TSD6",n,source)
        self.layers = RepeatedAxes(self.layers,visits)
        if channels==48:
            half_context(self.base.context.kernel)


def protection(scores,clean,teacher):
    # Each interleaved microbatch contains two draws for each of 12 physical
    # packet/scene pairs, then two clean controls. No ground-truth TX is used.
    confidence,label = clean.softmax(1).max(1)
    previous = margin(teacher,label)
    current = margin(scores,label)
    trust = ((confidence>=.90)&(previous>0)).float()
    shortfall = F.relu(previous.clamp(0.,1.5)-current-.05)
    keep = (trust*F.smooth_l1_loss(shortfall,torch.zeros_like(shortfall),
                                   reduction="none",beta=.5)).mean()
    def change(x):
        a,b = x[:-2].chunk(2)
        d = a-b
        return d-d.mean(1,keepdim=True)
    noise = F.smooth_l1_loss(change(scores),change(teacher),beta=.5)
    return keep,noise


def objective(net,key,aux,data,reader,transform,side,progress):
    # Keep the same compact timing curriculum and the .012 response weight
    # throughout; use a single frozen-reader forward for every objective.
    loss,log,scores = timing.objective(net,"TSD0",aux,data,reader,transform,side,
                                       progress,return_scores=True)
    keep,noise = protection(scores,data["clean_scores"],data["teacher_scores"])
    style = CONFIG[key][-1]
    ramp = min(1.,max(0.,(progress-.25)/.25))
    if style!="signal":
        loss = loss+ramp*.016*keep
    if style=="paired":
        loss = loss+ramp*.008*noise
    return loss,torch.cat((loss.detach().view(1),log[1:],keep.detach().view(1),noise.detach().view(1)))


def accumulate(net,key,aux,data,reader,transform,side,progress):
    return timing.freq.prior.accumulate(net,key,aux,data,reader,transform,side,progress,
                                        objective_fn=objective)
