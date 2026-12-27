"""Offset-matched test of PA agreement on the non-leading templates."""
import numpy as np
from scipy.special import logsumexp

from . import branch_correlation as branch, cohort_agreement as original, identity_mixture as mix
from .identity_mixture import SPACE, DEPTH, encode, extract, cached_replay

VERSION='osr-cohort-offset-1'
ARMS=('quartet','peak_event','weighted','pa_event',
      'tail_match','pa_tail','exact_offset','support_offset')
PRIMARY='support_offset'


def level(x):
    return logsumexp(x,axis=-1)-np.log(x.shape[-1])


def penalty(h,alpha):
    """The log normalizer paid for reusing h in two opposing softmax arguments."""
    return level(h)+level(-alpha*h)-level((1.-alpha)*h)


def estimate(panel,rule):
    f,n,m=panel.shape
    if f!=5 or n!=m or n<4 or not np.isfinite(panel).all():
        raise ValueError('Expected five registration tables')
    other=panel[:,~np.eye(n,dtype=bool)].reshape(f,n,n-1)
    alpha=rule[1,0]*rule[1,4]
    return penalty(other,alpha).mean(0)


def increments(h,similarity,rule,offset):
    beta,_,_,_,scale=rule[1]
    alpha=beta*scale
    prior=original.increments(h,similarity,rule)
    row,peak=np.nonzero(h==h.max(1,keepdims=True))
    keep=np.arange(h.shape[1])!=peak[:,None]
    x=h[row][keep].reshape(len(row),-1)
    z=scale*similarity[row][keep].reshape(len(row),-1)
    a=(1.-alpha)*x
    u=level(a+z)-level(a)-level(z)

    def pooled(values):
        return np.bincount(row,weights=values,minlength=len(h))/np.bincount(row,minlength=len(h))

    unrestricted=prior[:,0]+pooled(u)
    return np.column_stack((prior[:,3],unrestricted,unrestricted-pooled(penalty(x,alpha)),
                            unrestricted-offset.mean()))


class Offset(branch.Correlation):
    version=VERSION

    @classmethod
    def register(cls,batch,previous=None,params=None):
        state=super().register(batch,previous,params)
        n=len(state.x)
        pairs=mix.observations(state.x,state.params['table'])
        rule=mix.calibration(pairs)
        state.params[f'mix_{n}']=rule
        state.params[f'offset_{n}']=estimate(pairs[...,0],rule)
        return state

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as data:
            for n in state.counts:
                rule=data[f'mix_{n}']
                offset=data[f'offset_{n}']
                if rule.shape!=(2,5) or not np.isfinite(rule).all():
                    raise ValueError('Invalid conditional PA statistics')
                if offset.shape!=(n,) or not np.isfinite(offset).all():
                    raise ValueError('Invalid enrollment offset')
                state.params[f'mix_{n}']=rule
                state.params[f'offset_{n}']=offset
        return state

    def replay(self,quartet,stages):
        scores,evidence,witness=super().replay(quartet,stages)
        n=len(self.x)
        common=scores[:,[0,1,2,6]]
        delta=increments(evidence[:,n:2*n],witness[:,1],self.params[f'mix_{n}'],
                         self.params[f'offset_{n}'])
        return np.column_stack((common,common[:,3:4]+delta)),evidence,witness


class Membership(branch.Membership):
    version,arms,primary,backend=VERSION,ARMS,PRIMARY,Offset

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
