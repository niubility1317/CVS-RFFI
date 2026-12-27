"""Per-identity partial similarity of a probe after conditioning on all its rivals."""
from functools import cached_property

import numpy as np

from . import band_span as band,cohort_offset as base
from .band_span import DEPTH,SPACE,encode,extract
from .device_predictive import INDICES

VERSION='osr-partial-identity-1'
ARMS=(*band.ARMS[:5],'partial_band','partial_free','partial_linked')
PRIMARY='partial_linked'


def latent(x):
    # Each original and mapped PAMF view is normalized independently.
    v=x[:,INDICES,:].astype(float)
    v/=np.maximum(np.linalg.norm(v,axis=2,keepdims=True),1.e-10)
    return v.reshape(len(v),-1)/np.sqrt(v.shape[1])


def grams(q,x):
    kb,d=band.grams(q,x)
    a=latent(q)
    b=a if q is x else latent(x)
    return np.stack((kb[2],a@b.T)),np.stack((d[2],(a*a).sum(1)))


def partial(model,cross,diagonal):
    u,total=model.coordinates(cross,diagonal)
    coef=u@model.solve
    remain=np.maximum(total-(coef*u).sum(1),0.)
    # Schur complement of the other TX: squared unique gain is coef_i^2 / precision_ii.
    variance=remain[:,None]*model.solve.diagonal()+coef**2
    return np.divide(coef,np.sqrt(variance),out=np.zeros_like(coef),where=variance>1.e-16)


def responses(models,cross,diag):
    return np.stack([partial(m,g,d) for m,g,d in zip(models,cross,diag,strict=True)],axis=1)


def peaks(z):
    if z.ndim!=3 or z.shape[1]!=2 or not np.isfinite(z).all():
        raise ValueError('Invalid partial correlations')
    band_peak,native_peak=z.max(2).T
    free=(band_peak+native_peak)/2.
    linked=z.mean(1).max(1)
    return np.column_stack((band_peak,free,linked))


def episodes(K,summary=peaks):
    if K.ndim!=3 or K.shape[0] not in (2,6) or K.shape[1]!=K.shape[2] or K.shape[1]%5 or K.shape[1]<20:
        raise ValueError('Need complete five-shot support kernels')
    ix=np.arange(K.shape[1]).reshape(-1,5)
    for f in range(5):
        probes=ix[:,f]
        supports=np.delete(ix,f,axis=1)
        for i in range(len(ix)):
            keep=np.delete(supports,i,axis=0).ravel()
            models=band.fit(K[:,keep][:,:,keep],4)
            z=responses(models,K[:,probes][:,:,keep],K[:,probes,probes])
            yield i,summary(z)


def calibration(K,summary=peaks):
    a,b=[],[]
    for i,z in episodes(K,summary):
        a.append(np.delete(z,i,axis=0))
        b.append(z[i])
    pos,neg=np.concatenate(a),np.stack(b)
    center=(pos.mean(0)+neg.mean(0))/2.
    variance=(pos.var(0)+neg.var(0))/2.
    slope=np.divide(pos.mean(0)-neg.mean(0),variance,out=np.zeros_like(variance),where=variance>1.e-12)
    return np.stack((center,slope))


def adjust(control,z,rule,summary=peaks):
    return np.column_stack((control,control[:,None]+np.tanh(.5*(summary(z)-rule[0])*rule[1])))


class Partial(base.Offset):
    version,depth=VERSION,DEPTH
    kernel=staticmethod(grams)
    summary=staticmethod(peaks)

    @cached_property
    def bank(self):
        return self.x.reshape(-1,self.depth,320)

    @cached_property
    def gram(self):
        return self.kernel(self.bank,self.bank)[0]

    @cached_property
    def models(self):
        return band.fit(self.gram,5)

    def calibrate(self):
        return calibration(self.gram,self.summary)

    @classmethod
    def register(cls,batch,previous=None,params=None):
        state=super().register(batch,previous,params)
        state.params[f'partial_{len(state.x)}']=state.calibrate()
        return state

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                rule=f[f'partial_{n}']
                if rule.shape!=(2,3) or not np.isfinite(rule).all():
                    raise ValueError('Invalid partial calibration')
                state.params[f'partial_{n}']=rule
        return state

    def full(self,q):
        prior,h,w=super().trace(q)
        z=responses(self.models,*self.kernel(q,self.bank))
        update=adjust(prior[:,6],z,self.params[f'partial_{len(self.x)}'],self.summary)
        return np.column_stack((prior[:,:4],update)),h,w,z

    def trace(self,q):
        return self.full(q)[:3]


class Membership(band.Membership):
    version,arms,primary,backend=VERSION,ARMS,PRIMARY,Partial

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
