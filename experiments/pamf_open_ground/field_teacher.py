"""Training-only short-field teacher on generated waveforms. Student uses ordinary PAMF."""
import numpy as np
import torch
from torch.nn import functional as F

from . import boundary, synthetic
from .clean_geometry import pack_virtual, geometry
from .source import require
from .protection import REFERENCE_SEED

WEIGHTS={"spool":0.005,"snear":0.005,"spermute":0.005,"ssingle":0.005,"sclean":0.005,"slow":0.001,"shigh":0.02,"skl":0.005}
ROWS=list(WEIGHTS)
COLUMNS=['genuine','rival','unique','pull','repel','teacher_hit','student_hit','agreement',
         'field_loss','weighted_loss']


def short_field(iq):
    # Same twelve frequency bins and short-field residual as the R35/R40 analytical diagnostic.
    shape=iq.shape[:-2]
    x=(iq[...,0,:]+1j*iq[...,1,:]).reshape(-1,256)[:,40:160].astype(complex)
    x=synthetic.rotate(x,-synthetic.offset(x,20),1)
    bins=(synthetic.T[synthetic.KEEP]//4)%20
    v=np.fft.fft(x.reshape(-1,6,20).mean(1),axis=1)[:,bins]/20
    v/=synthetic.SHORT[synthetic.KEEP]
    v=v/v.mean(1,keepdims=True)-1
    z=np.concatenate([v.real,v.imag],axis=1).reshape(*shape,24)
    require(np.isfinite(z).all(),'Invalid simulated field response')
    return z.astype(np.float32)


def partition(a,b):
    require(a!=b,'Distinct receiver domains required')
    other=[j for j in range(6) if j!=a and j!=b]
    return [int(a)]+other[:2],[int(b)]+other[2:]


def field_scores(z,item,mode):
    a,b,scene,k,u=item
    if mode=='ssingle':
        return geometry(pack_virtual(z,item))
    left,right=partition(a,b)
    ref=F.normalize(z[left].mean((0,2)),dim=-1)
    probes=F.normalize(z[right].mean((0,2)),dim=-1)
    order=np.r_[k,u].reshape(2,6)
    if mode=='snear':
        order=order[::-1]
    elif mode=='spermute':
        order=np.roll(order,1,axis=1)
    return probes[order.ravel().tolist()]@ref[k.tolist()].T


class FieldEpisodes:
    def __init__(self,mode,source,steps=666):
        self.mode=mode
        self.base=boundary.BoundaryEpisodes('brepel',source,steps)
        x,y=synthetic.synthesize(REFERENCE_SEED,'blend',True,return_clean=True)
        self.samples=torch.utils.dlpack.from_dlpack(y if mode=='sclean' else x).cuda()
        self.field=F.normalize(torch.utils.dlpack.from_dlpack(short_field(y)).cuda(),dim=-1)
        self.plan=synthetic.schedule(REFERENCE_SEED,steps//6)

    def batch(self,i):
        ref=field_scores(self.field,self.plan[i],self.mode)
        z=pack_virtual(self.samples,self.plan[i])
        return torch.cat((self.base.batch(i),z)),ref


def agreement(student,teacher):
    x=student-student.mean(1,keepdim=True)
    y=teacher-teacher.mean(1,keepdim=True)
    return F.cosine_similarity(x,y,dim=1,eps=.01).mean()


def loss(z,teacher,mode,tau,pull_weight=.005):
    require(z.shape==(90,160) and teacher.shape==(12,6) and not teacher.requires_grad,
            'Wrong reference task')
    g,b=boundary.scores(z[:48])
    pull=F.softplus(boundary.SLOPE*(tau-g)).mean()
    repel=F.softplus(boundary.SLOPE*(b-tau)).mean()
    unique=((g>=tau)&(b<tau)).float().mean()
    score=geometry(z[48:])
    similarity=agreement(score,teacher)
    if mode=='skl':
        distill=F.kl_div(F.log_softmax(24.*score,dim=1),F.softmax(4.*teacher,dim=1),reduction='batchmean')
    else:
        distill=1.-similarity
    total=pull_weight*pull+.015*repel+WEIGHTS[mode]*distill
    classes=torch.arange(6,device=z.device)
    hit=(teacher[:6].argmax(1)==classes).float().mean()
    own=(score[:6].argmax(1)==classes).float().mean()
    return total,torch.stack([g.mean(),b.mean(),unique,pull,repel,hit,own,similarity,distill,total]).detach()
