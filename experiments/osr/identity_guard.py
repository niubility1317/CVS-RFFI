"""Protect registered identity contrasts from a frozen session attenuation operator."""
import numpy as np

from . import day_subspace as day, registration_wccn as w
from .spectral import SPACE, extract

VERSION = 'osr-wisig-identity-guard-1'
ARMS = ('quartet', 'peak_event', 'center', 'center_event',
        'day_soft', 'day_event', 'protected', 'protected_event')
PRIMARY = 'protected_event'


def summary(path, seed):
    """Ground-derived statistics only. No per-record training features."""
    with np.load(path, allow_pickle=False) as f:
        if (set(f.files) != {'axes','strength','seed','space'}
                or int(f['seed'])!=seed or str(f['space'])!=SPACE):
            raise ValueError('Wrong day summary')
        params = dict(axes=f['axes'], strength=f['strength'])
    day.check(params)
    return params


def residual_axes(centers, directions):
    """Right-project the date axes off the span of between-device differences."""
    x = centers.astype(float)
    # The first device is only a numerical origin. Pair differences span the same space.
    delta = x[1:] - x[0]
    _, s, vh = np.linalg.svd(delta, full_matrices=False)
    basis = vh[s>np.finfo(float).eps*max(delta.shape)*s[0]]
    return directions - (directions@basis.T)@basis


def protect(bank, metric):
    # If T=I-V^T L V, the nearest symmetric operator fixing all contrasts
    # is I-(VP)^T L (VP), where P projects onto their orthogonal complement.
    # Do not normalize VP again: its length encodes the amount of overlap.
    result = []
    for (i,d),(directions,gain,rho) in zip(w.VIEWS,metric,strict=True):
        if len(directions):
            centers = bank[:,:,i,:d].mean(1,dtype=float)
            directions = residual_axes(centers, directions)
        result.append((directions,gain,rho))
    return tuple(result)


class Protected(day.DaySpace):
    version = VERSION

    @staticmethod
    def comparisons(bank, params):
        day.check(params)
        table = params['table']
        original = day.mapping(params,bank.shape[1],False)
        return (w.Comparison(bank,table),
                w.Comparison(bank,table,original),
                w.Comparison(bank,table,protect(bank,original)))


class Membership(day.Membership):
    version, arms, primary, backend = VERSION, ARMS, PRIMARY, Protected

    def identity_scores(self, h, arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
