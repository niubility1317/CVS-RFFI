"""Prune only the two response contexts, leaving the selected decision layers intact."""
import torch
from torch import nn

import sfx5_directions as direction
from panel import SFX5_CURVE_ARMS as KEYS
from pdv_distill import FOLDS, fold_loss
from sfx5_guard import moments, fold, clip_folds


# Natural width, hard width, epochs of same-fold context distillation.
CONFIG = dict(zip(KEYS,(
    (28,28,0), (24,24,0), (24,24,2),
    (16,16,0), (32,8,0), (16,16,2),
    (8,8,0), (8,32,0), (8,8,2),
    (4,4,0), (2,2,0), (4,4,2),
),strict=True))
GROUPS = tuple(KEYS[i:i+3] for i in range(0,len(KEYS),3))


def contexts(net):
    return nn.ModuleList([net.base.natural.context,net.base.hard.context])


@torch.no_grad()
def calibrate(net,iq,rx):
    q = iq[None].expand(FOLDS,-1,-1)
    gram,targets = [],[]
    for c in contexts(net):
        h = c[:2](q)
        gram.append(moments(h,rx))
        targets.append(c[2](h))
    return gram,targets


@torch.no_grad()
def compress(net,key,gram=None):
    for j,c in enumerate(contexts(net)):
        width = CONFIG[key][j]
        if width!=32:
            c[0],c[2] = fold(c[0],c[2],width,5,None if gram is None else gram[j])
    return net.eval().requires_grad_(False)


def build(parent,key,n):
    return compress(direction.build("DCP1",parent,n),key)


def distill(net,iq,rx,targets,epochs,seed):
    layers = contexts(net).requires_grad_(True)
    opt = torch.optim.AdamW(layers.parameters(),lr=.00008,weight_decay=.0001,fused=True)
    batches = len(iq)//312
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,batches*epochs,eta_min=.000002)
    gen = torch.Generator().manual_seed(seed)
    history = []
    for _ in range(epochs):
        metrics = iq.new_zeros(3)
        for ix in torch.randperm(len(iq),generator=gen).view(-1,312):
            ix = ix.to(iq.device)
            opt.zero_grad(set_to_none=True)
            x = iq[ix][None].expand(FOLDS,-1,-1)
            losses = []
            for layer,target in zip(layers,targets,strict=True):
                ref = target[:,ix]
                per = (layer(x)-ref).square().mean(2)/ref.square().mean(2).clamp_min(1.e-6)
                losses.append(fold_loss(per,rx[ix]))
            sum(losses).backward()
            norm = clip_folds(layers)
            opt.step()
            schedule.step()
            metrics += torch.stack([v.detach() for v in losses]+[norm.mean()])
        if not metrics.isfinite().all():
            raise FloatingPointError("Nonfinite curve loss")
        history.append((metrics/batches).tolist())
    layers.requires_grad_(False)
    return history
