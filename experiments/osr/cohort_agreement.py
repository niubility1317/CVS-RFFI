"""Separate the common level of PA evidence from the alignment of template scores."""
import numpy as np
from scipy.special import logsumexp

from . import identity_mixture as source
from .identity_mixture import SPACE, DEPTH, encode, extract, cached_replay

VERSION='osr-cohort-agreement-1'
ARMS=('quartet','peak_event','weighted','pa_event',
      'pa_mixture','cohort_level','cohort_match','tail_match')
PRIMARY='tail_match'


def decompose(h,llr):
    """Baseline log-mixture, permutation-null level, alignment and off-peak alignment."""
    if h.ndim!=2 or h.shape!=llr.shape or h.shape[1]<3:
        raise ValueError('Need aligned similarities and at least three templates')
    n=h.shape[1]
    level=logsumexp(llr,axis=1)-np.log(n)
    total=logsumexp(h+llr,axis=1)-logsumexp(h,axis=1)
    # Recompute the normalizers on the remaining gallery. Subtracting
    # probabilities from one loses precision when the peak dominates.
    row,peak=np.nonzero(h==h.max(1,keepdims=True))
    keep=np.arange(n)!=peak[:,None]
    x=h[row][keep].reshape(-1,n-1)
    y=llr[row][keep].reshape(-1,n-1)
    tail=logsumexp(x+y,axis=1)-logsumexp(x,axis=1)-logsumexp(y,axis=1)+np.log(n-1)
    # Average over all possible choices of the single peak when it is tied.
    tail=np.bincount(row,weights=tail,minlength=len(h))/np.bincount(row,minlength=len(h))
    return total,level,total-level,tail


def increments(h,similarity,rule):
    beta,known,other,_,scale=rule[1]
    llr=(similarity-beta*h-.5*(known+other))*scale
    total,level,alignment,tail=decompose(h,llr)
    return np.column_stack((total,level,alignment,total+tail))


class Agreement(source.Mixture):
    version=VERSION
    compute=staticmethod(increments)


class Membership(source.Membership):
    version,arms,primary,backend=VERSION,ARMS,PRIMARY,Agreement

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
