"""A second 160-D open-set output. The classification forward is left untouched."""
import math

import numpy as np
import torch
from torch.nn import functional as F

from . import boundary, field_teacher
from .source import require
from .worker import array, tensor
from .synthetic import N, HELD, FRESH, score_features

PLANS={"r025":[0.0025,"spool"],"r100":[0.01,"spool"],"r400":[0.04,"spool"],"r1000":[0.1,"spool"],"rbare":[0.01,"none"],"rnear":[0.01,"snear"],"rperm":[0.01,"spermute"],"rstrong":[0.01,"shigh"]}
ROWS=list(PLANS)


def basis(w):
    require(w.shape==(6,160),'Expected original six-class head')
    return torch.linalg.qr(w.detach().float().T,mode='reduced').Q


def inject(z,r,q,amount):
    """Mix a unit reference residual orthogonal to z and all current class directions."""
    require(z.shape==r.shape and z.ndim==2 and z.shape[1]==160 and q.shape==(160,6) and
            0.<amount<1.,'Wrong feature or fraction')
    x=F.normalize(z.float(),dim=1)
    t=F.normalize(x-(x@q)@q.T,dim=1,eps=1.e-7)
    v=r.float()-(r.float()@q)@q.T
    v=F.normalize(v-(v*t).sum(1,keepdim=True)*t,dim=1,eps=1.e-7)
    return math.sqrt(1.-amount)*x+math.sqrt(amount)*v


def capture(reader,iq,amount,q=None):
    response=[]
    hook=reader.response_projection.register_forward_hook(lambda m,i,o:response.append(o))
    try:
        z=reader.features(iq)
    finally:
        hook.remove()
    require(len(response)==1,'Expected exactly one response')
    if q is None:
        q=basis(reader.core.id_backbone.cls_head.weight)
    return z,inject(z,response[0],q,amount)


class OpenEpisodes:
    def __init__(self,row,source,steps=666):
        self.amount,self.teacher=PLANS[row]
        self.base=(boundary.BoundaryEpisodes('brepel',source,steps) if self.teacher=='none'
                   else field_teacher.FieldEpisodes(self.teacher,source,steps))

    def step(self,reader,i,tau):
        if self.teacher=='none':
            _,z=capture(reader,self.base.batch(i),self.amount)
            extra,h=boundary.boundary_loss(z,'brepel',tau)
            return extra,torch.cat((h[:3],h[4:6],h.new_zeros(4),h[-1:]))
        iq,teacher=self.base.batch(i)
        _,z=capture(reader,iq,self.amount)
        return field_teacher.loss(z,teacher,self.teacher,tau)


@torch.no_grad()
def extract(reader,iq,row,check=False):
    amount=PLANS[row][0]
    q=basis(reader.core.id_backbone.cls_head.weight)
    batches=[]
    for i in range(0,len(iq),128):
        x=tensor(iq[i:i+128])
        z,mixed=capture(reader,x,amount,q)
        logits=reader.classify_features(z)
        if check:
            require(torch.equal(logits,reader.classify_features(reader.features(x))),
                    'Default logits changed during capture')
        batches.append((z,mixed,logits))
    native,opened,logits=[torch.cat(group) for group in zip(*batches)]
    err=(opened@q-math.sqrt(1.-amount)*(F.normalize(native,dim=1)@q)).abs().max()
    norm_err=(opened.norm(dim=1)-1.).abs().max()
    require(bool(torch.isfinite(logits).all()) and float(err)<1.e-4 and float(norm_err)<1.e-4,
            'Nonfinite classifier or projection failed')
    return native,opened,logits


def write_pair(out,row,reader,iq,name):
    native,opened,_=extract(reader,iq,row)
    for key,v in [('',native),('open_',opened)]:
        with (out/f'virtual_{key}{name}.npy').open('xb') as f:
            np.save(f,array(v).reshape(6,N,11,160))


def score_pair(out,freeze):
    threshold=freeze['thresholds']['open']
    def read_scores(name,sd):
        x=np.load(out/f'virtual_open_{name}.npy',allow_pickle=False)
        return score_features(x,threshold,sd)
    extra=dict(student=read_scores('unseen',HELD),fresh={})
    for sd in FRESH:
        extra['fresh'][str(sd)]={group:read_scores(f'{group}_{sd}',sd)
                                 for group in ('student','clean_student')}
    return extra
