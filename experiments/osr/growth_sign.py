"""A monotone combination of signed coverage evidence and new-block support."""
import numpy as np
from scipy.special import softmax

from . import band_growth as old
from .band_growth import DEPTH,SPACE,encode,extract

VERSION='osr-growth-sign-1'
ARMS=(*old.ARMS[:5],'conditional_gain','unweighted_gain','signed_gain')
PRIMARY='signed_gain'


def aggregate(value,prob):
    """For negative evidence, confidence in the new block must soften the penalty."""
    return np.column_stack((prob*value,value,np.where(value>=0,prob,1.-prob)*value))


def adjust(control,h,z,rule,old):
    if z.shape!=(len(control),3) or rule.shape!=(2,3) or not np.isfinite(z).all():
        raise ValueError('Invalid conditional growth')
    prob=softmax(h,axis=1)[:,old:].sum(1)
    value=np.tanh(.5*(z[:,2]-rule[0,2])*rule[1,2])
    return np.column_stack((control,control[:,None]+aggregate(value,prob)))


class Sign(old.Gain):
    version=VERSION
    correction=staticmethod(adjust)


def cached_replay(root,cfg,state,ids):
    return replay_inputs(root,cfg,state,ids,old.ARMS)


def replay_inputs(root,cfg,state,ids,expected):
    """Reuse only the pre-decision response arrays, never stored margins or acceptance bits."""
    source=root.parent/cfg['branch_ref']/'osr'
    stages=[]
    for i,n in enumerate(state.gate.counts):
        with np.load(source/f'pred-{n}.npz',allow_pickle=False) as f:
            if (str(f['space'])!=state.space or tuple(f['arms'])!=expected or
                    str(f['split'])!=cfg['splits'][i] or tuple(f['names'])!=state.names[:n]
                    or not np.array_equal(f['ids'],ids)):
                raise ValueError('Unmatched coverage inputs')
            h=f['evidence'].reshape(len(ids),4,n)
            stages.append((h[:,1],f['witness']))
            z=f['predictive']
    prior,evidence,witness=state.gate.replay(h[:,0],stages)
    return state.gate.combine(prior,evidence,z),evidence,witness,z


class Membership(old.Membership):
    version,arms,primary,backend=VERSION,ARMS,PRIMARY,Sign

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
