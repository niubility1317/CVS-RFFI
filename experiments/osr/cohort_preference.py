"""Remove regression feedback from off-peak evidence and estimate template preferences."""
import numpy as np
from scipy.special import logsumexp, softmax

from . import branch_correlation as branch, cohort_agreement as previous, identity_mixture as mix
from .identity_mixture import SPACE, DEPTH, encode, extract, cached_replay

VERSION='osr-cohort-preference-1'
ARMS=('quartet','peak_event','weighted','pa_event',
      'pa_mixture','tail_match','pa_tail','preference_tail')
PRIMARY='preference_tail'


def preferences(w,scale):
    """For each excluded peak, average PA probabilities over non-self comparisons."""
    f,n,m=w.shape
    if f!=5 or n!=m or n<4 or not np.isfinite(w).all():
        raise ValueError('Expected five square registration tables')
    profile=np.zeros((n,n))
    for peak in range(n):
        keep=np.arange(n)!=peak
        z=scale*w[:,keep][:,:,keep]
        z[:,np.eye(n-1,dtype=bool)]=-np.inf
        profile[peak,keep]=softmax(z,axis=2).mean((0,1))
    return profile


def increments(h,similarity,rule,profile):
    beta,_,_,_,scale=rule[1]
    prior=previous.increments(h,similarity,rule)
    total=prior[:,0]
    n=h.shape[1]
    row,peak=np.nonzero(h==h.max(1,keepdims=True))
    keep=np.arange(n)!=peak[:,None]
    x=(1.-beta*scale)*h[row][keep].reshape(-1,n-1)
    z=scale*similarity[row][keep].reshape(-1,n-1)
    prob=profile[peak][keep].reshape(-1,n-1)
    # log(p.q) with independent PA scores. No h term remains inside q.
    paired=logsumexp(x+z,axis=1)-logsumexp(x,axis=1)-logsumexp(z,axis=1)
    reference=np.log((softmax(x,axis=1)*prob).sum(1))

    def pooled(v):
        return np.bincount(row,weights=v,minlength=len(h))/np.bincount(row,minlength=len(h))

    uniform=pooled(paired+np.log(n-1))
    adjusted=pooled(paired-reference)
    return np.column_stack((total,prior[:,3],total+uniform,total+adjusted))


class Preference(branch.Correlation):
    version=VERSION

    @classmethod
    def register(cls,batch,previous=None,params=None):
        state=super().register(batch,previous,params)
        n=len(state.x)
        pairs=mix.observations(state.x,state.params['table'])
        rule=mix.calibration(pairs)
        state.params[f'mix_{n}']=rule
        state.params[f'preference_{n}']=preferences(pairs[...,1],rule[1,4])
        return state

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as data:
            for n in state.counts:
                rule=data[f'mix_{n}']
                profile=data[f'preference_{n}']
                if rule.shape!=(2,5) or not np.isfinite(rule).all():
                    raise ValueError('Invalid conditional PA statistics')
                if (profile.shape!=(n,n) or not np.allclose(profile.sum(1),1.)
                        or np.any(profile.diagonal()!=0.) or np.any(profile[~np.eye(n,dtype=bool)]<=0.)):
                    raise ValueError('Invalid template probabilities')
                state.params[f'mix_{n}']=rule
                state.params[f'preference_{n}']=profile
        return state

    def replay(self,quartet,stages):
        scores,evidence,witness=super().replay(quartet,stages)
        n=len(self.x)
        common=scores[:,[0,1,2,6]]
        delta=increments(evidence[:,n:2*n],witness[:,1],self.params[f'mix_{n}'],
                         self.params[f'preference_{n}'])
        return np.column_stack((common,common[:,3:4]+delta)),evidence,witness


class Membership(branch.Membership):
    version,arms,primary,backend=VERSION,ARMS,PRIMARY,Preference

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
