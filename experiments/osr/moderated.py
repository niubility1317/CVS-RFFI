"""Shrink within-device traces and require a common identity across PAMF views."""
from functools import cached_property

import numpy as np
from scipy.special import logsumexp

from . import cohort_agreement as base
from .device_predictive import D, SPACE, DEPTH, blocks, cached_replay, encode, extract, marginal

VERSION='osr-moderated-1'
ARMS=('quartet','peak_event','weighted','pa_event',
      'shared_marginal','local_marginal','shared_joint','local_joint')
PRIMARY='local_joint'


def moments(x):
    """Per-TX sample trace and its Gaussian sampling variance. No other TX enters."""
    if (x.ndim!=4 or x.shape[2:]!=(len(D),320) or x.shape[1]<3 or
            not np.isfinite(x).all()):
        raise ValueError('Invalid support for trace moderation')
    m=x.shape[1]-1
    center=x.mean(1)
    a=(x-center[:,None]).transpose(0,2,1,3)
    gram=(a@a.swapaxes(-1,-2))/m
    tr=gram.trace(axis1=-2,axis2=-1)
    sq=(gram*gram).sum((-1,-2))
    noise=2*m/((m-1)*(m+2))*np.maximum(sq-tr**2/m,0.)
    return center,tr,noise


def moderate(tr,noise):
    """Positive-part estimate of signal variance divided by observed dispersion."""
    avg=tr.mean(0)
    variance=tr.var(0,ddof=1)
    signal=np.maximum(variance-noise.mean(0),0.)
    alpha=np.divide(signal,variance,out=np.zeros_like(avg),where=variance>0.)
    return np.maximum(avg+alpha*(tr-avg),1.e-12),alpha


def pool(ratios):
    # Single latent TX under a uniform prior, equal exponents sum to one.
    log_evidence=(ratios*D).mean(2)
    joint=(logsumexp(log_evidence,axis=1)-np.log(ratios.shape[1]))/D.mean()
    return np.column_stack((marginal(ratios),joint))


class Gallery:
    def __init__(self,k,centers,tr,noise):
        if len(centers)<2:
            raise ValueError('Population needs at least two devices')
        self.origin=centers.mean(0)
        c=centers-self.origin
        shared=tr.mean(0)
        b=np.maximum(np.einsum('nvj,nvj->v',c,c)/(len(c)-1)-shared/k,0.)
        shared=np.maximum(shared,1.e-12)
        self.background=shared+b
        local,self.alpha=moderate(tr,noise)
        w=np.stack([np.broadcast_to(shared,local.shape),local])
        self.mean=(k*b/(w+k*b))[...,None]*c
        self.var=w*(1.+b/(w+k*b))
        self.norm=np.square(self.mean).sum(-1)

    def __call__(self,q):
        z=q-self.origin
        length=np.einsum('qvj,qvj->qv',z,z)[:,None,:]
        response=[]
        for mean,var,norm in zip(self.mean,self.var,self.norm,strict=True):
            dot=np.einsum('qvj,nvj->qnv',z,mean,optimize=True)
            err=np.maximum(length+norm-2*dot,0.)
            ratio=.5*(np.log(self.background/var)+length/self.background-err/var)
            response.append(pool(ratio))
        return np.stack(response,axis=1)


def episodes(x):
    if x.shape[:2]!=(len(x),5) or len(x)<4:
        raise ValueError('Need five supports per enrolled identity')
    for f in range(5):
        stats=moments(np.delete(x,f,axis=1))
        for i in range(len(x)):
            keep=np.arange(len(x))!=i
            # The excluded TX contributes no center, noise, or trace to either model.
            model=Gallery(4,*(v[keep] for v in stats))
            yield i,model(x[:,f])


def calibration(x):
    positive,negative=[],[]
    for i,values in episodes(x):
        positive.append(values[np.arange(len(x))!=i])
        negative.append(values[i])
    a,b=np.concatenate(positive),np.stack(negative)
    center=(a.mean(0)+b.mean(0))/2
    var=(a.var(0)+b.var(0))/2
    slope=np.divide(a.mean(0)-b.mean(0),var,out=np.zeros_like(var),where=var>1.e-12)
    return np.stack((center,slope))


def increments(z,rule):
    if (z.ndim!=3 or z.shape[1:]!=(2,len(D)+1) or rule.shape!=(2,2,len(D)+1)
            or not np.isfinite(z).all() or not np.isfinite(rule).all()):
        raise ValueError('Invalid moderated predictive evidence')
    v=np.tanh(.5*(z-rule[0])*rule[1])
    return np.column_stack((v[:,:,:-1].mean(2),v[:,:,-1]))


class Moderated(base.Agreement):
    version=VERSION

    @classmethod
    def register(cls,batch,previous=None,params=None):
        state=super().register(batch,previous,params)
        state.params[f'cal_{len(state.x)}']=calibration(blocks(state.x))
        return state

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as data:
            for n in state.counts:
                rule=data[f'cal_{n}']
                if rule.shape!=(2,2,len(D)+1) or not np.isfinite(rule).all():
                    raise ValueError('Invalid moderated model')
                state.params[f'cal_{n}']=rule
        return state

    @cached_property
    def gallery(self):
        return Gallery(5,*moments(blocks(self.x)))

    def combine(self,prior,z):
        return np.column_stack((prior[:,:4],prior[:,7:8]+increments(z,self.params[f'cal_{len(self.x)}'])))

    def trace(self,q):
        prior,h,w=super().trace(q)
        return self.combine(prior,self.gallery(blocks(q))),h,w


class Membership(base.Membership):
    version,arms,primary,backend=VERSION,ARMS,PRIMARY,Moderated

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
