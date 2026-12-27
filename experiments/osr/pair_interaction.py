"""Membership evidence from excess coactivation of two distinct enrolled templates."""
import numpy as np
from scipy.special import softmax

from . import branch_correlation as branch, cohort_agreement as old, identity_mixture as mix
from .cohort_agreement import SPACE, DEPTH, encode, extract, cached_replay

VERSION='osr-pair-interaction-1'
ARMS=('quartet','peak_event','weighted','pa_event',
      'tail_match','pair_full','pair_additive','pair_only')
PRIMARY='pair_only'


def moments(scores):
    """Matched-size pseudo-known and pseudo-unknown template distributions."""
    f,n,m=scores.shape
    if f!=5 or n!=m or n<4 or not np.isfinite(scores).all():
        raise ValueError('Need five square registration score tables')
    eye=np.eye(n,dtype=bool)
    # Axis order: fold, probe identity, omitted identity, remaining candidates.
    p=softmax(np.where(eye[None,None,:,:],-np.inf,scores[:,:,None,:]),axis=-1)
    def second(values):
        rows=values.reshape(-1,n)
        return (rows.T@rows)/len(rows)
    return np.stack((second(p[:,~eye]),second(p[:,eye])))


def interaction(matrix):
    """Project off-diagonal values away from any constant plus row/column effects."""
    n=len(matrix)
    z=matrix.copy()
    np.fill_diagonal(z,0.)
    sums=z.sum(1)
    out=z-(sums[:,None]+sums[None,:])/(n-2)+sums.sum()/((n-1)*(n-2))
    np.fill_diagonal(out,0.)
    return out


def evidence(h,prob):
    n=h.shape[1]
    # One uniform pseudo-device per hypothesis. An ordered pair has n^2 outcomes.
    pos,neg=n*prob+1./(n*n)
    full=np.log(pos/neg)
    pure=interaction(full)
    p=softmax(h,axis=1)
    def average(a):
        return ((p@a)*p).sum(1)
    a,b=average(full),average(pure)
    return np.column_stack((a,a-b,b))


class PairGate(branch.Correlation):
    version=VERSION

    @classmethod
    def register(cls,batch,previous=None,params=None):
        state=super().register(batch,previous,params)
        n=len(state.x)
        pairs=mix.observations(state.x,state.params['table'])
        state.params[f'mix_{n}']=mix.calibration(pairs)
        state.params[f'pair_{n}']=moments(pairs[...,0])
        return state

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as data:
            for n in state.counts:
                rule=data[f'mix_{n}']
                prob=data[f'pair_{n}']
                if rule.shape!=(2,5) or not np.isfinite(rule).all():
                    raise ValueError('Invalid PA calibration')
                if (prob.shape!=(2,n,n) or np.any(prob<0.) or not np.allclose(prob.sum((1,2)),1.)
                        or not np.allclose(prob,prob.transpose(0,2,1))):
                    raise ValueError('Invalid pair probabilities')
                state.params[f'mix_{n}']=rule
                state.params[f'pair_{n}']=prob
        return state

    def replay(self,quartet,stages):
        scores,bank,witness=super().replay(quartet,stages)
        n=len(self.x)
        h=bank[:,n:2*n]
        common=scores[:,[0,1,2,6]]
        tail=common[:,3:4]+old.increments(h,witness[:,1],self.params[f'mix_{n}'])[:,3:4]
        shifts=evidence(h,self.params[f'pair_{n}'])
        return np.column_stack((common,tail,tail+shifts)),bank,witness


class Membership(branch.Membership):
    version,arms,primary,backend=VERSION,ARMS,PRIMARY,PairGate

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
