"""Switch only the labeled registration packets in balanced E75 episodes."""
import numpy as np
import torch

from . import boundary
from .source import require

MIX_SEED=boundary.RADIO_SEED+3


def clean_bank(x,order):
    require(order.shape==(15,6,70) and len(x)==6300,'Expected the original L_s only')
    return np.stack([x[order[:,:,slot].ravel()].reshape(15,6,2,5,2,256)
                     for slot in boundary.slots()])


def clean_reference(bank,clean,item):
    s,a,b,g,h,p=item
    support=clean[s,a,:,g].flatten(0,1)
    query=bank[s,b,:,h][:,p.tolist()].flatten(0,1)
    return torch.cat((support,query))


def clean_mask(plan,fifths):
    """Use nested assignments within each five occurrences of the same scene."""
    require(type(fifths) is int and 0<=fifths<=5,'Whole fifths of the schedule required')
    scene=np.asarray([p[0] for p in plan])
    require(len(plan)==5550 and np.array_equal(np.bincount(scene),[925]*6),
            'Expected all six E75 scenes and 5550 updates')
    rng=np.random.default_rng(MIX_SEED)
    mask=np.zeros(len(plan),dtype=bool)
    for s in range(6):
        ix=np.flatnonzero(scene==s).reshape(-1,5)
        ranks=np.stack([rng.permutation(5) for _ in ix])
        mask[ix[ranks<fifths]]=True
    return mask


class MixedReferences:
    """Real part of a FieldEpisodes step. Its synthetic task stays unchanged."""

    def __init__(self,base,clean,fifths):
        require(base.virtual is None and clean.shape==base.real.shape,
                'Expected a matched labeled bank without embedded virtual rows')
        self.real=base.real
        self.clean=clean
        self.plan=base.plan
        self.mask=clean_mask(self.plan,fifths)

    def batch(self,i):
        if self.mask[i]:
            return clean_reference(self.real,self.clean,self.plan[i])
        return boundary.pack(self.real,self.plan[i])
