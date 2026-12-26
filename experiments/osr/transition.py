"""Calibrate the *opening event* by replaying a deleted support identity through history."""
from pathlib import Path

import numpy as np
from scipy.special import expit,softmax

from .fusion import extract,logits
from .expansion import mixture

VERSION = 'osr-opening-1'
ARMS = ('joint','joint_update','omit_gain','omit_absolute','omit_odds',
        'event_gain','event_absolute','event_odds')
PRIMARY = 'event_odds'


def pool(h):
    # One support device can be absent. Never count its -inf placeholder in the mean.
    count = np.isfinite(h).sum(1)
    if (count==0).any():
        raise ValueError('Empty replay group')
    return np.logaddexp.reduce(h,axis=1)-np.log(count)


def comparison(h,split):
    old,batch = h[:,:split],h[:,split:]
    a,b = pool(old),pool(batch)
    return np.column_stack((b-a,b,b-np.logaddexp(0.,a))),batch.max(1)-old.max(1)


def replay(h,counts,cuts):
    for i,n in enumerate(counts):
        current = h[:,:n]
        row = cuts[i]
        margin = pool(current)-row[0]
        if i==0:
            scores = np.repeat(margin[:,None],len(ARMS),axis=1)
            continue
        tests,win = comparison(current,counts[i-1])
        calibrated = tests-row[5:8]
        calibrated[:,row[8:11].astype(bool)] = np.inf
        gates = np.column_stack((tests[:,0]-row[1],tests-row[2:5],calibrated))
        scores[:,1:] = np.minimum(margin[:,None],np.maximum(scores[:,1:],np.minimum(win[:,None],gates)))
        scores[:,0] = margin
    return scores


def event_cut(values,eligible,budget):
    if eligible.sum()<=budget:
        return 0.,True
    ordered = np.sort(values[eligible])
    # Equality is acceptance. For ties straddling the budget, reject the entire tie.
    return np.nextafter(ordered[-budget-1],np.inf),False


def calibrate(h,counts,cuts):
    n = h.shape[1]
    if h.shape[0]!=n*5 or not np.isfinite(h).all():
        raise ValueError('Incomplete support folds')
    row = np.zeros(11)
    row[0] = np.quantile(mixture(h),.05)
    audit = np.zeros((3,4),dtype=int)
    if not counts:
        return row,audit
    split = counts[-1]
    y = np.arange(len(h))%n
    old = y<split
    row[1] = np.quantile(comparison(h[old],split)[0][:,0],.98,method='higher')
    absent = h[old].copy()
    absent[np.arange(len(absent)),y[old]] = -np.inf
    tests,win = comparison(absent,split)
    row[2:5] = np.quantile(tests,.98,axis=0,method='higher')
    prev = replay(absent,counts,cuts)
    feasible = (pool(absent)>=row[0])&(win>=0.)
    budget = len(absent)//50
    for j in range(3):
        eligible = (prev[:,5+j]<0.)&feasible
        row[5+j],row[8+j] = event_cut(tests[:,j],eligible,budget)
        audit[j,:3] = [len(absent),int(eligible.sum()),budget]
    now = replay(absent,counts+[n],np.vstack([cuts,row]))
    audit[:,3] = ((prev[:,5:]<0)&(now[:,5:]>=0)).sum(0)
    if np.any(audit[:,3]>budget):
        raise RuntimeError('Opening budget not enforced on held support')
    return row,audit


class Transition:
    def __init__(self,x,counts,cuts,audit,params):
        self.x,self.counts,self.cuts,self.audit,self.params = x,counts,cuts,audit,params

    @classmethod
    def register(cls,batch,previous=None,params=None):
        if batch.ndim!=4 or batch.shape[1:]!=(5,43,320) or len(batch)<2:
            raise ValueError('Replay needs at least two identities in each block')
        if previous is None:
            if params is None or params['table'].shape!=(5,142):
                raise ValueError('Missing paired table')
            x,counts,cuts,audit = batch.copy(),[],np.empty((0,11)),[]
        else:
            if params is not None:
                raise ValueError('Cannot replace frozen membership scores')
            x = np.concatenate((previous.x,batch))
            counts,cuts,audit,params = previous.counts,previous.cuts,list(previous.audit),previous.params
        held = np.concatenate([logits(x[:,i],np.delete(x,i,axis=1),params)[0][3] for i in range(5)])
        row,diag = calibrate(held,counts,cuts)
        return cls(x,counts+[len(x)],np.vstack([cuts,row]),np.stack(audit+[diag]),params)

    def scores(self,q):
        h = logits(q,self.x,self.params)[0][3]
        if not np.isfinite(h).all():
            raise ValueError('Invalid verification scores')
        return replay(h,self.counts,self.cuts),h

    def verify_one(self,feature,candidate,arm=PRIMARY):
        if not 0<=candidate<len(self.x):
            raise ValueError('Unregistered candidate')
        s,h = self.scores(feature[None])
        known = float(expit(mixture(h)[0]))
        hit = known*float(softmax(h[0])[candidate])
        value = float(s[0,ARMS.index(arm)])
        return dict(candidate=int(candidate),accepted=value>=0,margin=value,version=VERSION,
                    proxy=dict(correct=hit,wrong=known-hit,unknown=1-known),evidence=h[0].tolist())

    def save(self,path):
        with Path(path).open('xb') as f:
            np.savez(f,version=VERSION,support=self.x,counts=self.counts,
                     cuts=self.cuts,audit=self.audit,**self.params)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            if str(f['version'])!=VERSION or f['counts'][-1]!=len(f['support']):
                raise ValueError('Wrong opening snapshot')
            return cls(f['support'],f['counts'].tolist(),f['cuts'],f['audit'],dict(table=f['table']))
