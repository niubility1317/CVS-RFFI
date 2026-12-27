"""Penalty for requiring two streams to point to the same registered device."""
import numpy as np

from . import field_projector as fld
from .field_projector import DEPTH,SPACE,encode,extract
from .growth_sign import replay_inputs
from .cohort_offset import Offset

VERSION='osr-profile-gap-1'
ARMS=(*fld.ARMS[:5],'field_full','profile_cap','profile_gap')
PRIMARY='profile_gap'


def deficit(h,v):
    # Subtract row maxima separately to avoid cancellation and preserve exact ties.
    if h.ndim!=2 or h.shape!=v.shape or not np.isfinite(h).all() or not np.isfinite(v).all():
        raise ValueError('Invalid identity fields')
    return ((h.max(1,keepdims=True)-h)+(v.max(1,keepdims=True)-v)).min(1)


def adjust(control,h,z,rule):
    ref=fld.adjust(control,h,z,rule)[:,-1]
    penalty=.5*deficit(h,z[:,2]*rule[2,2])
    return np.column_stack((control,ref,control-np.tanh(penalty),control-penalty))


class Profile(fld.Fields):
    version=VERSION

    def combine(self,prior,h,z):
        n=len(self.x)
        update=adjust(prior[:,6],h[:,n:2*n],z,self.params[f'field_{n}'])
        return np.column_stack((prior[:,:4],update))

    def full(self,q):
        prior,h,w=Offset.trace(self,q)
        z=fld.responses(self.models,*fld.grams(q,self.bank))
        return self.combine(prior,h,z),h,w,z


def cached_replay(root,cfg,state,ids):
    return replay_inputs(root,cfg,state,ids,fld.ARMS)


class Membership(fld.Membership):
    version,arms,primary,backend=VERSION,ARMS,PRIMARY,Profile

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
