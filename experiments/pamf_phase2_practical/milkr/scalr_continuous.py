"""R17B: learn direction-specific costs before the winner actually changes."""
import numpy as np
from scipy.special import expit

from . import scalr_dual as dual
from .scalr_oneshot import extract


def arms(k,n):
    base = dual.arms(k,n)
    if not n:
        return base
    return tuple(a for a in base if a!='full') + (
        'r17a','smooth_mean','smooth_shared','smooth_dual','smooth_old','smooth_point','full')


def reserve(gap, delta, point, probability, old, valid, k):
    """Lost probability mass of an incumbent known to be correct on held support."""
    current = gap >= 0
    correct = valid & (current == old)
    sign = np.where(current, 1., -1.)
    def costs(change, power):
        loss = 2*probability*np.maximum(
            expit(np.abs(gap))-expit(sign*(gap+change)), 0.)
        moment = loss**power
        pooled = float(moment[correct].mean()) if correct.any() else 0.
        def side(mask):
            group = correct & mask
            return ((moment[group].sum()+k*pooled)/(group.sum()+k))**(1./power)
        return np.array([side(current),side(~current)])
    return dict(mean=costs(delta,1), rms=costs(delta,2), point=costs(point,2))


def fit(features,x,pred,y,ids,fixed,previous=None,anchor=None):
    return dual.fit(features,x,pred,y,ids,fixed,previous,anchor,reserve_fn=reserve)
