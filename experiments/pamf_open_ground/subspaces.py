"""Source-only feature readouts, fit before V. Existing joint head remains unchanged."""
import sys

import torch
from torch.nn import functional as F
from .model import WIDTHS,NAMES
from .source import require
from .worker import array

PARENTS = dict(ce='20261229-phase1-pamf-scratch-wisig-m6-r04',detce='20261229-phase1-pamf-evalgeom-wisig-m12-r09',bridge='20261229-phase1-pamf-dualgeom-wisig-m12-r10')
FIELDS = ('native',*NAMES,'head','residual','joint','white_native','white_residual','white_sig','white_joint')


def rowspace(weight):
    w=F.normalize(weight.double(),dim=1)
    w=w-w.mean(0,keepdim=True)
    _,s,vh=torch.linalg.svd(w,full_matrices=False)
    require(tuple(w.shape)==(4,160) and s[2]>1.e-7,'Expected four different class weights')
    return vh[:3].contiguous()


def decomposition(parts,z,q):
    layers = dict(zip(NAMES,parts.split(WIDTHS,dim=-1)))
    x=F.normalize(z.double(),dim=-1)
    head=x@q.T
    return dict(native=z,**layers,head=head.float(),residual=F.normalize(x-head@q,dim=1).float())


def whiten_fit(x):
    # All classes, domains and acquisition days are balanced in the training grid.
    x=F.normalize(x.double(),dim=-1)
    require(x.shape[0]==3360,'Only the strict L grid may be fitted')
    grid=x.reshape(12,4,70,-1)
    r=(grid-grid.mean((0,2),keepdim=True)).reshape_as(x)
    w=r.T@r/len(r)
    eig,basis=torch.linalg.eigh(w)
    ridge=eig.mean()
    require(bool(ridge>1.e-12),'Constant training field')
    transform=(basis*(eig.clamp_min(0)+ridge).rsqrt())@basis.T
    return x.mean(0).float(),transform.float()


@torch.no_grad()
def fit(parts,z,reader):
    q=rowspace(reader.core.id_backbone.cls_head.weight)
    fields=decomposition(parts,z,q)
    return dict(q=q,**{key:whiten_fit(fields[key]) for key in ('native','residual','sig')})


@torch.no_grad()
def encode(parts,z,state):
    fields=decomposition(parts,z,state['q'])
    for key in ('native','residual','sig'):
        mu,t=state[key]
        fields['white_'+key]=F.normalize((F.normalize(fields[key],dim=1)-mu)@t,dim=1)
    for prefix in ('','white_'):
        fields[prefix+'joint']=torch.cat((fields[prefix+'residual'],fields[prefix+'sig']),dim=-1)
    require(set(fields)==set(FIELDS),'Missing source readout')
    return {k:array(v) for k,v in fields.items()}


if __name__=='__main__':
    from .centered import run
    run(sys.argv[1],subspaces=True)
