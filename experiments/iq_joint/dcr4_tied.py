"""Tied scalar codebooks with an explicit zero code and physical index storage."""
import torch
from torch import nn
from torch.nn.utils import parametrize

import dcr4_rank as rank
from panel import DCR_TIED_ARMS as KEYS
from risk_field import FoldLinear

# Code bits, fraction pruned by magnitude (per mille), front only, Lloyd rounds.
PLANS = dict(zip(KEYS, (
    (8,0,True,6),(8,100,True,6),
    (10,0,False,6),(9,0,False,6),(8,0,False,6),(7,0,False,6),
    (6,0,False,6),(4,0,False,6),(10,10,False,6),(8,10,False,6),
    (10,30,False,6),(8,30,False,6),(8,60,False,6),(8,100,False,6),
    (8,200,False,6),(8,350,False,6),
),strict=True))


def fit_row(w,n,prune,rounds):
    # Fit each bank independently. Reserve code 0 for exact zeros when pruning.
    mask = torch.ones(w.numel(),dtype=torch.bool)
    if prune:
        drop = w.numel()*prune//1000
        mask[w.abs().topk(drop,largest=False,sorted=False).indices] = False
    x = w[mask]
    offset = int(bool(prune))
    means = torch.linspace(float(x.min()),float(x.max()),n-offset,dtype=torch.float64)
    for _ in range(rounds):
        which = torch.searchsorted((means[:-1]+means[1:])*.5,x.double())
        count = torch.bincount(which,minlength=len(means))
        total = torch.bincount(which,weights=x.double(),minlength=len(means))
        means = torch.where(count>0,total/count.clamp_min(1),means)
    ids = torch.zeros(w.numel(),dtype=torch.long)
    ids[mask] = which+offset
    return ids,means.float()


class Lookup(nn.Module):
    """Only the shared centroids are Parameters. Persistent indices are counted separately."""
    def __init__(self,w,groups,plan,fit):
        super().__init__()
        bits,prune,_,rounds = plan
        self.shape = w.shape
        self.groups = groups
        self.zero = bool(prune)
        self.half_byte = bits==4
        self.length = w.numel()//groups
        # Limit the number of coefficients even in very small folded banks.
        size = min(2**bits,self.length//8)
        self.width = size-int(self.zero)
        if fit:
            entries = [fit_row(row,size,prune,rounds)
                       for row in w.detach().reshape(groups,-1)]
            ids = torch.stack([x[0] for x in entries])
            self._initial = torch.stack([x[1] for x in entries])
        else:
            ids = torch.zeros((groups,self.length),dtype=torch.long)
            self._initial = torch.zeros((groups,self.width))
        if self.half_byte:
            ids = nn.functional.pad(ids,(0,self.length%2))
            ids = ids[:,::2] | (ids[:,1::2]<<4)
        self.register_buffer("codes",ids.to(torch.uint8 if bits<=8 else torch.int16))

    def right_inverse(self,weight):
        initial = self._initial
        del self._initial
        return initial

    def forward(self,centroids):
        values = nn.functional.pad(centroids,(1,0)) if self.zero else centroids
        ids = self.codes
        if self.half_byte:
            ids = torch.stack((ids&15,ids>>4),2).flatten(1)[:,:self.length]
        return torch.gather(values,1,ids.long()).reshape(self.shape)


def ancestor(parent,n):
    if parent=="ECA3":
        return rank.ancestor(parent,n)
    return rank.build(parent,"ECA3",n)


def tie(net,key,fit):
    plan = PLANS[key]
    root = rank.front.core(net) if plan[2] else net
    for layer in list(root.modules()):
        w = layer._parameters.get("weight")
        if w is None or w.ndim<2 or w.numel()<1024:
            continue
        groups = w.size(0) if isinstance(layer,FoldLinear) else 1
        lookup = Lookup(w,groups,plan,fit)
        parametrize.register_parametrization(layer,"weight",lookup,unsafe=True)
    return net.requires_grad_(False).eval()


def build(key,parent,n):
    return tie(ancestor(parent,n),key,False)


@torch.no_grad()
def accounting(model):
    slots = code_bytes = centroids = zeros = 0
    for m in model.modules():
        if parametrize.is_parametrized(m,"weight"):
            p = m.parametrizations.weight
            slots += m.weight.numel()
            centroids += p.original.numel()
            zeros += int((m.weight==0).sum())
            code_bytes += p[0].codes.numel()*p[0].codes.element_size()
    remaining = sum(t.numel() for t in model.parameters())-centroids
    return dict(shared_centroids=centroids,unshared_parameters=remaining,
                expanded_parameters=remaining+slots,learned_index_count=slots,
                index_bytes=code_bytes,zero_entries=zeros,expanded_nonzero_upper=remaining+slots-zeros)
