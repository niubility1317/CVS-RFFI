"""Condition calibrated two-kernel support on OSR identity evidence before taking a decision."""
import numpy as np
from scipy.special import softmax

from . import partial_identity as partial
from .partial_identity import DEPTH,SPACE,encode,extract
from .growth_sign import replay_inputs
from .cohort_offset import Offset

VERSION='osr-candidate-strength-1'
ARMS=(*partial.ARMS[:5],'partial_linked','claim_peak','claim_mean')
PRIMARY='claim_mean'


def components(h,z,rule):
    if (h.ndim!=2 or z.shape!=(len(h),2,h.shape[1]) or rule.shape!=(2,3)
            or not np.isfinite(h).all() or not np.isfinite(z).all() or not np.isfinite(rule).all()):
        raise ValueError('Unmatched identity and verification evidence')
    responses=z.mean(1)
    change=np.tanh(.5*(responses-rule[0,2])*rule[1,2])
    ties=h==h.max(1,keepdims=True)
    hard=(change*ties).sum(1)/ties.sum(1)
    soft=(change*softmax(h,axis=1)).sum(1)
    return np.column_stack((hard,soft))


def adjust(s,h,z,rule):
    linked=partial.adjust(s,z,rule)[:,-1]
    return np.column_stack((s,linked,s[:,None]+components(h,z,rule)))


class Conditional(partial.Partial):
    version=VERSION

    def combine(self,prior,h,z):
        n=len(self.x)
        y=adjust(prior[:,6],h[:,n:2*n],z,self.params[f'partial_{n}'])
        return np.column_stack((prior[:,:4],y))

    def full(self,q):
        prior,h,w=Offset.trace(self,q)
        z=partial.responses(self.models,*partial.grams(q,self.bank))
        return self.combine(prior,h,z),h,w,z


def cached_replay(root,cfg,state,ids):
    return replay_inputs(root,cfg,state,ids,partial.ARMS)


class Membership(partial.Membership):
    version,arms,primary,backend=VERSION,ARMS,PRIMARY,Conditional

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
