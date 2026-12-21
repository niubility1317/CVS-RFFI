"""Foldwise reduced-rank response distillation and whole-path removal."""
import torch
from torch import nn

import dcr4_blocks as blocks
import dcr4_front as front
import sfx5_directions as directions
import signed_risk
from pdv_distill import FOLDS, FoldLinear
from panel import DCR_RANK_ARMS as KEYS

# Rank per RX fold (0 keeps dense IQ), optional direction KD, keep SRK / PDV.
PLANS = dict(zip(KEYS, (
    *((r,None,True,True) for r in (96,80,64,48,32,24,16,8)),
    (64,"DGD3",True,True),(32,"DGD4",True,True),
    (24,"DGD5",True,True),(8,"DGD6",True,True),
    (0,None,False,True),(32,None,False,True),
    (0,None,True,False),(0,None,False,False),
),strict=True))


def layers(base):
    return (base.natural.context,base.hard.context,base.head.prior.state,base.head.stream)


@torch.no_grad()
def regress(base,iq,rx):
    # Each fold only sees its own teacher, with its held-out RX removed.
    # Whiten output scales, then truncate the SVD of centered teacher activations.
    # W V times V^T is the minimum-error projection under this empirical metric.
    work = torch.cat([c[0].weight[:,:2048] for c in layers(base)],2).double()
    projections,readouts,offsets,centers = [],[],[],[]
    if len(rx)!=len(iq) or iq.shape[1:]!=(2048,) or set(rx.tolist())!=set(range(FOLDS)):
        raise ValueError("Incomplete IQ calibration folds")
    for j,w in enumerate(work):
        y = iq[rx!=j].double()@w
        mean = y.mean(0)
        sd = y.std(0,unbiased=False).clamp_min(1.e-6)
        a = (y-mean)/sd
        _,v = torch.linalg.eigh(a.T@a)
        v = v.flip(1)
        projections.append((w/sd)@v)
        readouts.append(v.T*sd)
        offsets.append(mean)
        centers.append((mean/sd)@v)
    return tuple(torch.stack(t).float().cpu() for t in (projections,readouts,offsets,centers))


class Readout(FoldLinear):
    def __init__(self,rank,tail,width):
        super().__init__(rank+tail,width)
        self.rank = rank

    def forward(self,x):
        # The four banks receive the same concatenated IQ basis. Each selects
        # just its own fold; the last two banks also keep all 417 context values.
        width = FOLDS*self.rank
        own = x[0,:,:width].reshape(x.shape[1],FOLDS,self.rank).transpose(0,1)
        return super().forward(torch.cat((own,x[:,:,width:]),2))


@torch.no_grad()
def project(base,rank,fit):
    proj = nn.Linear(2048,FOLDS*rank,bias=False)
    if fit is not None:
        p,q,mean,center = fit
        proj.weight.copy_(p[:,:,:rank].transpose(1,2).reshape(-1,2048))
        delta = mean-(center[:,None,:rank]@q[:,:rank]).squeeze(1)
    start = 0
    for c in layers(base):
        w,b = c[0].weight,c[0].bias
        width = w.size(2)
        new = Readout(rank,w.size(1)-2048,width)
        if fit is not None:
            sl = slice(start,start+width)
            new.weight.copy_(torch.cat((q[:,:rank,sl],w[:,2048:]),1))
            new.bias.copy_(b+delta[:,None,sl])
        c[0] = new
        start += width
    return proj


class Recovery(nn.Module):
    def __init__(self,net,key,fit=None,aligned=False):
        super().__init__()
        rank,direction,srk,pdv = PLANS[key]
        if direction and not aligned:
            directions.pack(net,direction)
        self.n,self.base,self.field = net.n,net.base,net.field
        self.srk,self.pdv = srk,pdv
        self.proj = project(self.base,rank,fit) if rank else nn.Identity()
        if not srk:
            del self.base.parent.library.heads,self.base.parent.head
        if not pdv:
            del self.base.natural,self.base.hard,self.base.head
            if not srk:
                del self.base.parent.library.dsp
        self.eval().requires_grad_(False)

    def prefix(self,y):
        return self.base.parent.library.base.baseline(y)

    def finish(self,z,y):
        if self.srk:
            parent = self.base.parent
            items = parent.library.from_baseline(y,z)
            z = signed_risk.choose(parent.key,*parent.score_proposals(*items))[0]
        if self.pdv:
            z,a,h,iq = self.base.from_parent(y,z)
            parts = self.base.design((z,a,h,self.proj(iq)))
            z = self.base.apply_head(parts)[0]
        return self.field(y,z)

    def forward(self,y):
        if y.ndim!=2 or y.size(1)!=self.n or y.dtype!=torch.complex64:
            raise ValueError("Invalid packet geometry")
        return self.finish(self.prefix(y),y)


def ancestor(parent,n):
    if parent=="ECA3":
        return front.build("ECA3","TCA6",n)
    return blocks.build(parent,"TCA6","ECA3",n)


def build(key,parent,n):
    return Recovery(ancestor(parent,n),key)
