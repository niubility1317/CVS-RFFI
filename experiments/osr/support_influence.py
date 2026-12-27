"""Influence of each supporting packet on the frozen per-template comparison."""
from functools import cached_property

import numpy as np
from scipy.special import logsumexp

from . import axis_transfer as axis, cohort_agreement as original, relative, witness_persistence
from .cohort_agreement import SPACE, DEPTH, encode, extract
from .cycle_pair import cached_prefix
from .spectral import DEPTH as BASE
from experiments.pamf_phase2_practical.io import read

VERSION='osr-support-influence-1'
ARMS=('quartet','peak_event','weighted','pa_event',
      'tail_match','absolute_drop','relative_drop','relative_jack')
PRIMARY='relative_jack'


class Deletions:
    """Drop a candidate's own packet without perturbing any of its other anchors."""
    def __init__(self,comparison):
        x=comparison.bank
        if x.ndim!=4 or x.shape[1:]!=(5,BASE,320) or len(x)<relative.PANEL:
            raise ValueError('Need five support packets and six original anchors')
        self.x=x
        self.table=comparison.table
        _,panel=relative.responses(x.reshape(-1,BASE,320),x[:relative.PANEL],self.table[0])
        self.rows=panel.reshape(len(x),5,relative.PANEL,-1)
        self.native=x[:,:,axis.NATIVE].astype(float)
        self.deletions=[]
        for i in range(5):
            sub=np.delete(x,i,axis=1)
            refs=np.delete(self.rows,i,axis=1).mean(1)
            centers=np.delete(self.native,i,axis=1).mean(1)
            self.deletions.append((sub,refs,centers))

    def raw(self,q,score,probes,refs,centers):
        ref=relative.match_features(score,probes,refs)
        # Match the first twelve (unweighted) coordinates of axis.features.
        # A candidate among the anchors is always excluded from its reference mean.
        native=np.empty((len(q),len(self.x),12))
        a=q[:,axis.NATIVE].astype(float)
        for j in axis.ORDER:
            native[:,j:j+1]=axis.similarity(a,centers[j:j+1],self.native[axis.ORDER[axis.ORDER!=j]])[:,:,:12]
        if len(self.x)>len(axis.ORDER):
            native[:,6:]=axis.similarity(a,centers[6:],self.native[:6])[:,:,:12]
        z=np.concatenate((ref,native),axis=2)
        return z@self.table[2,:z.shape[2]]+self.table[2,-1]

    def __call__(self,q):
        h,probes=relative.responses(q,self.x,self.table[0])
        full=self.raw(q,h,probes,self.rows.mean(1),self.native.mean(1))
        effects=[]
        for sub,refs,centers in self.deletions:
            # Only the direct pair score uses the smaller bank. In particular,
            # the query's response to every reference packet remains fixed.
            direct=relative.responses(q,sub,self.table[0])[0]
            effects.append(full-self.raw(q,direct,probes,refs,centers))
        return np.stack(effects,axis=2)


def adjustments(h,effects):
    if effects.shape!=(*h.shape,5) or not np.isfinite(effects).all():
        raise ValueError('Misaligned support effects')
    worst=np.maximum(0.,effects.max(axis=2))
    # Delete-one jackknife standard error for K=5.
    se=np.sqrt(.8*np.square(effects-effects.mean(2,keepdims=True)).sum(2))
    def difference(cost):
        return logsumexp(h-cost,axis=1)-logsumexp(h,axis=1)
    def centered(cost):
        return difference(cost)-(logsumexp(-cost,axis=1)-np.log(h.shape[1]))
    return np.column_stack((difference(worst),centered(worst),centered(se)))


def combine(prior,h,effects):
    tail=prior[:,7:8]
    return np.column_stack((prior[:,:4],tail,tail+adjustments(h,effects)))


class Influence(original.Agreement):
    version=VERSION

    @cached_property
    def deletions(self):
        return Deletions(self.comparison)

    def trace(self,q):
        scores,evidence,witness=super().trace(q)
        effects=self.deletions(q[:,:BASE])
        n=len(self.x)
        return combine(scores,evidence[:,n:2*n],effects),evidence,witness


def cached_replay(root,cfg,state,ids):
    parent=root.parent/cfg['mirror_ref']
    meta=read(parent/'osr/complete.json')
    if (meta['module']!='pamf-f0-2701-r69-stf-mirror-v1' or meta['parent']!=cfg['parent']
            or meta['model_seed']!=cfg['seed'] or meta['truth_read'] or meta['query_fit']):
        raise ValueError('Unusable blind prefix')
    q=cached_prefix(parent/'prediction-input','query',ids)
    prior,evidence,witness=witness_persistence.cached_replay(root,cfg,state,ids)
    effects=np.concatenate([state.gate.deletions(q[i:i+128]) for i in range(0,len(q),128)])
    n=len(state.names)
    return combine(prior,evidence[:,n:2*n],effects),evidence,witness,effects


class Membership(original.Membership):
    version,arms,primary,backend=VERSION,ARMS,PRIMARY,Influence

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
