"""Absolute four/five-shot compatibility using angles in two support kernels."""
from functools import cached_property

import numpy as np

from . import band_span as band,cohort_offset as base,partial_identity as partial
from .band_span import DEPTH,SPACE,encode,extract

VERSION='osr-angular-depth-1'
ARMS=(*partial.ARMS[:5],'radial_joint','angular_free','angular_joint')
PRIMARY='angular_joint'


def triangle(a,b,c):
    """Angle at the probe, given squared distances to two supports and their separation."""
    den=2.*np.sqrt(a*b)
    cos=np.divide(a+b-c,den,out=np.zeros_like(den),where=den>0.)
    return np.where((a==0.)&(b==0.),np.pi/3.,np.arccos(np.clip(cos,-1.,1.)))


def responses(K,cross,diagonal,k):
    """Return per-TX mean distance contrasts and mean angles in both Hilbert spaces."""
    size=K.shape[-1]
    if (K.shape!=(2,size,size) or k<2 or size%k or cross.ndim!=3 or
            cross.shape[::2]!=(2,size) or diagonal.shape!=cross.shape[:2]):
        raise ValueError('Invalid support or probe kernel')
    n=size//k
    diag=K.diagonal(axis1=1,axis2=2)
    dx=diag[:,:,None]+diag[:,None,:]-2.*K
    dq=diagonal[:,:,None]+diag[:,None,:]-2.*cross
    dx=np.maximum(dx,0.)
    dq=np.maximum(dq,0.).reshape(2,-1,n,k)
    i,j=np.triu_indices(k,1)
    group=np.arange(n)[:,None]*k
    sides=dx[:,group+i,group+j][:,None]
    radial=sides.mean(3)-dq.mean(3)
    angular=triangle(dq[:,:,:,i],dq[:,:,:,j],sides).mean(3)-np.pi/3.
    result=np.concatenate((radial,angular),axis=0).transpose(1,0,2)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite per-device compatibility')
    return result


def peaks(z):
    if z.ndim!=3 or z.shape[1]!=4 or not np.isfinite(z).all():
        raise ValueError('Wrong depth channels')
    radial=z[:,:2].mean(1).max(1)
    free=z[:,2:].max(2).mean(1)
    joint=z[:,2:].mean(1).max(1)
    return np.column_stack((radial,free,joint))


def calibration(K):
    """One held probe per TX, then exclude a whole TX before taking all maxima."""
    if K.ndim!=3 or K.shape[0]!=2 or K.shape[1]!=K.shape[2] or K.shape[1]%5 or K.shape[1]<20:
        raise ValueError('Need complete five-shot support kernels')
    ix=np.arange(K.shape[1]).reshape(-1,5)
    pos,neg=[],[]
    for f in range(5):
        probes=ix[:,f]
        s=np.delete(ix,f,axis=1).ravel()
        # Per-TX descriptors are independent of every other template.
        z=responses(K[:,s][:,:,s],K[:,probes][:,:,s],K[:,probes,probes],4)
        for i in range(len(ix)):
            scores=peaks(np.delete(z,i,axis=2))
            pos.append(np.delete(scores,i,axis=0))
            neg.append(scores[i])
    a,b=np.concatenate(pos),np.stack(neg)
    var=(a.var(0)+b.var(0))/2.
    slope=np.divide(a.mean(0)-b.mean(0),var,out=np.zeros_like(var),where=var>1.e-12)
    return np.stack(((a.mean(0)+b.mean(0))/2.,slope))


def adjust(control,z,rule):
    return band.adjust(control,peaks(z),rule)


class Depth(base.Offset):
    version,depth=VERSION,DEPTH

    @cached_property
    def bank(self):
        return self.x.reshape(-1,DEPTH,320)

    @cached_property
    def gram(self):
        return partial.grams(self.bank,self.bank)[0]

    @classmethod
    def register(cls,batch,previous=None,params=None):
        state=super().register(batch,previous,params)
        state.params[f'depth_{len(state.x)}']=calibration(state.gram)
        return state

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as data:
            for n in state.counts:
                rule=data[f'depth_{n}']
                if rule.shape!=(2,3) or not np.isfinite(rule).all():
                    raise ValueError('Invalid stored angular comparison')
                state.params[f'depth_{n}']=rule
        return state

    def full(self,q):
        prior,h,w=super().trace(q)
        z=responses(self.gram,*partial.grams(q,self.bank),5)
        update=adjust(prior[:,6],z,self.params[f'depth_{len(self.x)}'])
        return np.column_stack((prior[:,:4],update)),h,w,z

    def trace(self,q):
        return self.full(q)[:3]


class Membership(band.Membership):
    version,arms,primary,backend=VERSION,ARMS,PRIMARY,Depth

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
