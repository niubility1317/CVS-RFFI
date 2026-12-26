"""Reconsider an old claim at each enrollment, with an unchanged new-entry policy."""
from pathlib import Path
import numpy as np

from . import admission,spectral,transition
from .spectral import SPACE,DEPTH,extract

VERSION = 'osr-renewal-1'
ARMS = ('joint','event_odds','quartet','quartet_event','peak_event',
        'renew_peak','renew_shift','renew_both')
PRIMARY = ARMS[-1]


def renewal(h,start):
    # Keep the *same* old winner in both denominators.
    old = h[:,:start]
    winner = old.argmax(1)
    after = admission.log_odds(h,winner)
    before = admission.log_odds(old,winner)
    return np.column_stack((after,after-before))


def terms(a,h,start,cut):
    score = transition.pool(h)-cut[1,0]
    proposed,win,_ = admission.values(a,h,start)
    opened = win if cut[2,5] else np.minimum(win,proposed[:,1]-cut[2,1])
    return score,opened


def fit_renewal(a,h,counts,cuts):
    limit = np.full(2,-np.inf)
    audit = np.zeros(6,int)
    if len(counts)==1:
        return limit,audit
    start = counts[-2]
    old = np.arange(len(h))%counts[-1]<start
    prev = admission.history(a[old],h[old],counts[:-1],cuts[:-1])[:,1]
    score,opened = terms(a[old],h[old],start,cuts[-1])
    eligible = (prev>=0)&(score>=0)&(opened<0)
    values = renewal(h[old],start)
    k = int(old.sum()//50)
    if eligible.sum()>k:
        limit = np.sort(values[eligible],axis=0)[k]
    rejected = values[eligible]<limit
    audit[:] = [old.sum(),eligible.sum(),k,*rejected.sum(0),rejected.all(1).sum()]
    if (audit[3:]>k).any():
        raise RuntimeError('Renewal exceeded its held-support loss allowance')
    return limit,audit


def replay(a,h,counts,cuts,limits):
    initial = transition.pool(h[:,:counts[0]])-cuts[0,1,0]
    prior = np.repeat(initial[:,None],3,axis=1)
    for j,n in enumerate(counts[1:],1):
        start = counts[j-1]
        score,opened = terms(a[:,:n],h[:,:n],start,cuts[j])
        retain = renewal(h[:,:n],start)-limits[j]
        # In the third variant only a simultaneous failure withdraws an old claim.
        valid = np.column_stack((retain,retain.max(1)))
        prior = np.minimum(score[:,None],np.maximum(np.minimum(prior,valid),opened[:,None]))
    return prior


class Revocation(admission.Admission):
    @classmethod
    def register(cls,batch,previous=None,params=None):
        obj = super().register(batch,previous,params)
        if previous is None:
            limits,checks = [],[]
        else:
            limits = list(previous.params['limits'])
            checks = list(previous.params['checks'])
        x = obj.x
        held = np.concatenate([spectral.heads(x[:,i],np.delete(x,i,axis=1),obj.params)[[0,3]]
                               for i in range(5)],axis=1)
        limit,check = fit_renewal(*held,obj.counts,obj.cuts)
        obj.params = dict(table=obj.params['table'],limits=np.stack(limits+[limit]),
                          checks=np.stack(checks+[check]))
        return obj

    def margins(self,a,h):
        base = super().margins(a,h)[:,[0,1,2,3,5]]
        extra = replay(a,h,self.counts,self.cuts,self.params['limits'])
        return np.column_stack((base,extra))

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            if (str(f['version'])!=VERSION or f['support'].shape!=(f['counts'][-1],5,DEPTH,320)
                    or f['limits'].shape!=(len(f['counts']),2)):
                raise ValueError('Wrong renewal snapshot')
            return cls(f['support'],f['counts'].tolist(),f['cuts'],f['audit'],
                       {k:f[k] for k in ('table','limits','checks')})


class Membership(admission.Membership):
    version,arms,primary,backend = VERSION,ARMS,PRIMARY,Revocation

    def identity_scores(self,h,arm):
        return h.reshape(2,-1)[int(ARMS.index(arm)>=2)]
