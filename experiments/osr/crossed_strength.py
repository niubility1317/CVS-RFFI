"""Cross PA evidence direction and enrollment-derived standardized strength."""
import numpy as np

from . import branch_correlation as branch, identity_mixture as mixture
from .identity_mixture import SPACE,DEPTH,encode,extract,cached_replay

VERSION='osr-crossed-strength-1'
ARMS=('quartet','peak_event','weighted','pa_event',
      'raw_cond_top','raw_cond_mix','cond_raw_top','cond_raw_mix')
PRIMARY='cond_raw_mix'


def exchange(rule):
    """Swap absolute standardized separation, leaving intercept centers and sign intact."""
    if rule.shape!=(2,5) or not np.isfinite(rule).all() or np.any(rule[:,3]<0):
        raise ValueError('Invalid enrollment moments')
    sd=np.sqrt(rule[:,3])
    strength=np.abs(rule[:,4])*sd
    crossed=rule.copy()
    crossed[:,4]=np.divide(np.sign(rule[:,4])*strength[::-1],sd,
                           out=np.zeros(2),where=rule[:,3]>1e-12)
    return crossed


def increments(h,similarity,rule):
    return mixture.increments(h,similarity,exchange(rule))


class Crossed(mixture.Mixture):
    version=VERSION
    compute=staticmethod(increments)


class Membership(branch.Membership):
    version,arms,primary,backend=VERSION,ARMS,PRIMARY,Crossed

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
