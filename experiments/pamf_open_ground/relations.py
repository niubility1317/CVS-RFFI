"""Preserve cross-receiver relationships in the original head input."""
import torch
from torch.nn import functional as F

from .source import require
from .model import WIDTHS
from .worker import array


FIELDS=('sig_mix','pa_mix','duo_mix','unit_mix')
WEIGHTED=('within_mix','stable_mix')


def capture(reader,x,forward):
    pa,sig=[],[]
    hooks=[reader.core.id_backbone.register_forward_hook(lambda m,i,o:pa.append(o['pa_local'])),
           reader.sequence_pool.output_projection.register_forward_pre_hook(lambda m,i:sig.append(i[0]))]
    try:
        z=forward(reader,x)
    finally:
        for hook in hooks:
            hook.remove()
    require(len(pa)==len(sig)==1 and pa[0].shape==(len(z),160) and sig[0].shape==(len(z),336),
            'Wrong pre-fusion shapes')
    return z,sig[0],pa[0]


def relative_drift(x,n):
    # Remove each TX mean across two domains before measuring movement.
    cell=F.normalize(x[:n],dim=-1).reshape(2,4,-1,x.shape[-1]).mean(2)
    centers=cell.mean(0)
    between=(centers-centers.mean(0)).square().sum(-1).mean()
    within=(cell-centers).square().sum(-1).mean()
    return torch.log1p(within/(between+1.e-6))


def dispersion(z,sig,pa,n,mode):
    require(n in (88,96) and len(z)==len(sig)==len(pa)==n+24,'Bad drift batch')
    d,s,p=(relative_drift(v,n) for v in (z,sig,pa))
    loss={'varbase':None,'varid':d,'varsig':s,'varpa':p,
          'varside':(s+p)/2,'varall':(d+s+p)/3}[mode]
    if loss is not None:
        require(loss.requires_grad,'Detached dispersion branch')
    return loss,torch.stack((d,s,p)).detach()


def variation(x):
    grid=x.double().reshape(12,4,70,-1)
    mean=grid.mean((0,2))
    between=float((mean-mean.mean(0)).square().sum(-1).mean())
    drift=float((grid.mean(2)-mean).square().sum(-1).mean())
    noise=float((grid-grid.mean(2,keepdim=True)).square().sum(-1).mean())
    require(drift+noise>1.e-10 and between>1.e-10,'Missing training variation')
    return between,drift,noise


def kernels(x,n):
    z=F.normalize(x,dim=-1)
    real=z[:n].reshape(2,-1,z.shape[-1])
    virt=z[n:].reshape(2,12,z.shape[-1])
    both=torch.cat((real,virt),dim=1)
    def centered(a,b):
        k=(a-a.mean(0))@(b-b.mean(0)).T
        return F.normalize(k.flatten(),dim=0,eps=1.e-8)
    return (centered(*both),centered(*virt),centered(real[0],virt[1]),centered(virt[0],real[1]))


def penalty(z,sig,pa,n,mode):
    require(n in (88,96) and len(z)==len(sig)==len(pa)==n+24,'Bad relation batch')
    source=kernels(z,n)
    def distance(x):
        return torch.stack([1.-(a*b).sum() for a,b in zip(source,kernels(x.detach(),n))])
    s=distance(sig)
    p=distance(pa)
    avg=.5*(s+p)
    raw={'laybase':None,'laysig':s[0],'laypa':p[0],'layboth':avg[0],
         'layproxy':avg[1],'laycross':avg[2:].mean()}[mode]
    return raw,torch.stack((s[0],p[0],avg[1],avg[2:].mean())).detach()


def blocks(parts,z):
    _,_,pa,_,sig=parts.split(WIDTHS,dim=-1)
    return [F.normalize(v,dim=-1) for v in (z,sig,pa)]


@torch.no_grad()
def fit(parts,z,weighted=False):
    require(z.shape==(3360,160) and len(parts)==3360,'Wrong relation L fold')
    # For independent draws, 1 - E[cosine] equals trace covariance of pooled unit vectors.
    scatter=[float(v.double().var(0,unbiased=False).sum()) for v in blocks(parts,z)]
    require(all(1.e-8<s<=1.000001 for s in scatter),'Degenerate pre-fusion block')
    weights={}
    for k,ratio in zip(FIELDS,((.75,.25,0.),(.75,0.,.25),(.75,.125,.125),(.75,.125,.125))):
        vals=[a/s if k!='unit_mix' else a for a,s in zip(ratio,scatter)]
        weights[k]=[w/sum(vals) for w in vals]
    state=dict(scatter=scatter,weights=weights)
    if weighted:
        measures=[variation(x) for x in blocks(parts,z)]
        state['variance']=measures
        for key in WEIGHTED:
            values=[]
            for r,(b,d,v) in zip((.75,.125,.125),measures):
                scale=1./(d+v) if key=='within_mix' else b/((d+v)*(b+d+v))
                values.append(r*scale)
            weights[key]=[a/sum(values) for a in values]
    return state


@torch.no_grad()
def encode(parts,z,state):
    vectors=blocks(parts,z)
    return {k:array(torch.cat([x*w**.5 for x,w in zip(vectors,weights) if w>0],dim=-1))
            for k,weights in state['weights'].items()}
