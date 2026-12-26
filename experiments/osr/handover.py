"""Handover to a new support-backed identity when competition invalidates an old one."""
from pathlib import Path

import numpy as np

from . import admission,revocation,spectral,transition
from .spectral import SPACE,DEPTH,extract

VERSION = 'osr-identity-handover-1'
ARMS = ('joint','event_odds','quartet','quartet_event','peak_event',
        'renew_peak','handover_live','handover_replay')
PRIMARY = ARMS[-1]


def nomination(a,h,start):
    # Require the very same new device to beat every competitor in both maps.
    col = start+h[:,start:].argmax(1)
    row = np.arange(len(col))
    def lead(v):
        other = v.copy()
        other[row,col] = -np.inf
        return v[row,col]-other.max(1)
    strength = np.minimum(admission.log_odds(a,col),admission.log_odds(h,col))
    return col,np.minimum(lead(a),lead(h)),strength


def transfer_limit(a,h,start,global_cut):
    stats = np.zeros(4,int)
    if not start:
        return np.inf,stats
    n = h.shape[1]
    y = np.arange(len(h))%n
    col,lead,score = nomination(a,h,start)
    accepted = (y>=start)&(transition.pool(h)>=global_cut)
    eligible = accepted&(col==y)&(lead>=0)
    cut = float(np.quantile(score[eligible],.05)) if eligible.any() else np.inf
    stats[:] = [(y>=start).sum(),accepted.sum(),eligible.sum(),(score[eligible]>=cut).sum()]
    return cut,stats


def replay(a,h,counts,cuts,limits,bounds):
    initial = transition.pool(h[:,:counts[0]])-cuts[0,1,0]
    base = live = full = initial
    for i,n in enumerate(counts[1:],1):
        start = counts[i-1]
        p,q = a[:,:n],h[:,:n]
        g,u = revocation.terms(p,q,start,cuts[i])
        r = revocation.renewal(q,start)[:,0]-limits[i,0]
        _,lead,score = nomination(p,q,start)
        transfer = np.minimum(lead,score-bounds[i])
        # All calculations are functions of a single query and frozen enrollment prefixes.
        live = np.minimum(g,np.maximum(u,np.minimum(live,np.maximum(r,transfer))))
        full = np.minimum(g,np.maximum.reduce((u,np.minimum(full,r),np.minimum(base,transfer))))
        base = np.minimum(g,np.maximum(base,u))
    return np.column_stack((live,full))


class Handover(revocation.Revocation):
    @classmethod
    def register(cls,batch,previous=None,params=None):
        obj = super().register(batch,previous,params)
        if previous is None:
            bounds,checks = [],[]
        else:
            bounds,checks = list(previous.params['bounds']),list(previous.params['new_checks'])
        x = obj.x
        held = np.concatenate([spectral.heads(x[:,i],np.delete(x,i,axis=1),obj.params)[[0,3]]
                               for i in range(5)],axis=1)
        start = obj.counts[-2] if previous is not None else 0
        cut,stats = transfer_limit(*held,start,obj.cuts[-1,1,0])
        obj.params.update(bounds=np.array(bounds+[cut]),new_checks=np.stack(checks+[stats]))
        return obj

    def margins(self,a,h):
        ref = super().margins(a,h)[:,:6]
        transfer = replay(a,h,self.counts,self.cuts,self.params['limits'],self.params['bounds'])
        return np.column_stack((ref,transfer))

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            if (str(f['version'])!=VERSION or f['support'].shape!=(f['counts'][-1],5,DEPTH,320)
                    or len(f['bounds'])!=len(f['counts'])):
                raise ValueError('Wrong handover snapshot')
            return cls(f['support'],f['counts'].tolist(),f['cuts'],f['audit'],
                       {k:f[k] for k in ('table','limits','checks','bounds','new_checks')})


class Membership(revocation.Membership):
    version,arms,primary,backend = VERSION,ARMS,PRIMARY,Handover

    def identity_scores(self,h,arm):
        return h.reshape(2,-1)[int(ARMS.index(arm)>=2)]
