"""Conditional impostor risk from held registration responses on other templates."""
import numpy as np
from scipy.special import logsumexp, softmax

from . import template_exposure as base
from .template_exposure import SPACE, DEPTH, extract, cached_evidence

VERSION = 'osr-local-exposure-1'
ARMS = ('quartet','peak_event','center','center_event',
        'weighted','weighted_event','local','local_event')
PRIMARY = 'local_event'


def bank(held,omit=None,remove=False):
    """One response profile and one vector of risk contributions per reference."""
    n=held.shape[1]
    allowed=~np.eye(n,dtype=bool)
    if omit is not None:
        allowed[omit]=False
        if remove:
            allowed[:,omit]=False
    z=np.where(allowed,held,-np.inf)
    total=logsumexp(z,axis=2,keepdims=True)
    den=np.logaddexp(total,np.log(allowed.sum(1).clip(min=1))[None,:,None])
    mass=np.exp(z-den).mean(0)
    return held.mean(0),mass,allowed


def conditional(probes,profile,mass,allowed):
    """k nearest reference devices, using Hellinger affinity off both axes.

    Distances never use the candidate score or the reference's self-score.
    A tie at the kth position divides the remaining weight among all tied TX.
    """
    n=len(profile)
    visible=allowed.any(0)
    i,j=np.nonzero(allowed)
    ix=np.arange(n)
    keep=visible & (ix!=i[:,None]) & (ix!=j[:,None])
    cols=np.nonzero(keep)[1].reshape(len(i),-1)
    if not cols.shape[1]:
        raise ValueError('No third-party templates')
    basis=np.sqrt(softmax(profile[i[:,None],cols],axis=1))
    count=allowed.sum(0)[visible]
    k=np.ceil(np.sqrt(count)).astype(int)
    scale=visible.sum()-1
    mean=(scale*mass.sum(0)[visible]/count).mean()
    out=np.zeros_like(probes,dtype=float)
    for start in range(0,len(probes),64):
        q=probes[start:start+64]
        sim=np.full((len(q),n,n),-np.inf)
        v=np.sqrt(softmax(q[:,cols],axis=2))
        sim[:,i,j]=-np.square(v-basis).sum(2)
        sim=sim[:,:,visible]
        cut=np.sort(sim,axis=1)[:,-k,np.arange(len(k))][:,None,:]
        better=sim>cut
        ties=sim==cut
        weight=better+ties*((k-better.sum(1))/ties.sum(1))[:,None,:]
        risk=scale*(weight*mass[None,:,visible]).sum(1)/k
        out[start:start+len(q),visible]=np.log((mean+.5)/(risk+.5))
    return out


def offsets(held,probes,omit=None,remove=False):
    q=np.atleast_2d(probes)
    control=base.shifts(held,omit,remove)[1]
    local=conditional(q,*bank(held,omit,remove))
    both=np.stack((np.broadcast_to(control,q.shape),local))
    return both[:,0] if probes.ndim==1 else both


class Local(base.Exposure):
    version=VERSION
    correct=staticmethod(offsets)

    @staticmethod
    def store(held,params):
        n=held.shape[1]
        base.Exposure.store(held,params)
        params[f'profile_{n}'],params[f'mass_{n}'],_=bank(held)

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                for name in ('profile','mass'):
                    key=f'{name}_{n}'
                    a=f[key]
                    if a.shape!=(n,n) or not np.isfinite(a).all():
                        raise ValueError('Invalid historical neighborhood')
                    state.params[key]=a
        return state

    def offset(self,probes,m,b):
        if not b:
            return self.params[f'shift_{m}'][1]
        return conditional(probes,self.params[f'profile_{m}'],self.params[f'mass_{m}'],
                           ~np.eye(m,dtype=bool))


class Membership(base.Membership):
    version,arms,primary,backend=VERSION,ARMS,PRIMARY,Local

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
