"""Separate shared from transmitter-specific motion using only the labeled training fold."""
import torch
from torch.nn import functional as F

from .relations import blocks
from .source import require
from .worker import array


FIELDS=('rx_native','keep_native','rx_mix','keep_mix','side_mix')


def components(x,n):
    require(n in (88,96) and len(x)==n+24,'Incorrect directional episode')
    cell=F.normalize(x[:n],dim=-1).reshape(2,4,-1,x.shape[-1]).mean(2)
    centers=cell.mean(0)
    between=(centers-centers.mean(0)).square().sum(-1).mean()
    offsets=cell-centers
    common=offsets.mean(1,keepdim=True)
    shared=common.square().sum(-1).mean()
    specific=(offsets-common).square().sum(-1).mean()
    return torch.log1p(torch.stack((shared,specific,shared+specific))/(between+1.e-6))


def penalty(z,sig,pa,n,mode):
    costs=torch.stack([components(v,n) for v in (z,sig,pa)])
    loss={'dirbase':None,'dirpa':costs[2,2],'pacommon':costs[2,0],'paspecific':costs[2,1],
          'allcommon':costs[:,0].mean(),'allspecific':costs[:,1].mean()}[mode]
    if loss is not None:
        require(loss.requires_grad,'Missing directional gradients')
    return loss,costs.flatten().detach()


def fit_block(x):
    require(x.ndim==2 and x.shape[0]==3360,'Only the strict L grid is permitted')
    cell=x.double().reshape(12,4,70,-1).mean(2)
    mean=cell.mean((0,1))
    tx=cell.mean(0)-mean
    domains=cell.mean(1)-mean
    _,s,q=torch.linalg.svd(tx,full_matrices=False)
    require(bool(s[2]>1.e-8),'Missing TX contrast')
    q=q[:3]
    residual=domains-(domains@q.T)@q
    state={'mean':mean.float()}
    for name,mat in (('rx',domains),('keep',residual)):
        _,sv,vh=torch.linalg.svd(mat,full_matrices=False)
        power=sv[:11].square()
        # Twelve centered observations give at most eleven nonzero directions.
        ridge=power.sum()/11.
        require(bool(ridge>1.e-15),'Empty domain subspace')
        state[name]=(vh[:11].contiguous().float(),(power/(power+ridge)).float())
    return state


def apply(x,state,name):
    q,gain=state[name]
    shift=(((x-state['mean'])@q.T)*gain)@q
    return F.normalize(x-shift,dim=1)


@torch.no_grad()
def fit(parts,z):
    return [fit_block(x) for x in blocks(parts,z)]


@torch.no_grad()
def encode(parts,z,info,weights):
    raw=blocks(parts,z)
    rx=[apply(x,state,'rx') for x,state in zip(raw,info)]
    keep=[apply(x,state,'keep') for x,state in zip(raw,info)]
    def fused(xs):
        return array(torch.cat([v*w**.5 for v,w in zip(xs,weights)],dim=-1))
    return dict(rx_native=array(rx[0]),keep_native=array(keep[0]),
                rx_mix=fused(rx),keep_mix=fused(keep),side_mix=fused([raw[0],*keep[1:]]))
