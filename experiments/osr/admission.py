"""Support-calibrated admission for a new winner against old, peer and unknown alternatives."""
from pathlib import Path
import numpy as np

from . import spectral,transition
from .spectral import SPACE,DEPTH,extract
from .portable import Membership as BaseMembership

VERSION = 'osr-entry-coverage-1'
ARMS = ('joint','event_odds','quartet','quartet_event','odds_protect','peak_event',
        'peak_protect','consensus')
PRIMARY = ARMS[-1]


def log_odds(h,winner):
    # Alternative hypotheses: unit unknown mass and every other registered identity.
    other = h.copy()
    row = np.arange(len(h))
    other[row,winner] = -np.inf
    return h[row,winner]-np.logaddexp(0.,np.logaddexp.reduce(other,axis=1))


def values(a,h,start):
    winner = start+h[:,start:].argmax(1)
    tests,win = transition.comparison(h,start)
    peak = log_odds(h,winner)
    consensus = np.minimum(peak,log_odds(a,winner))
    return np.column_stack((tests[:,2],peak,peak,consensus)),win,winner


def history(a,h,counts,cuts):
    for j,n in enumerate(counts):
        q = h[:,:n]
        margin = transition.pool(q)-cuts[j,1,0]
        if j==0:
            result = np.repeat(margin[:,None],4,axis=1)
        else:
            # In a deleted-device fold, a singleton past batch can be entirely absent.
            # It offers no new admission; the earlier decision still faces the global cut.
            present = ~np.isneginf(q[:,counts[j-1]:]).all(1)
            tests = np.full((len(q),4), -np.inf)
            win = np.full(len(q), -np.inf)
            if present.any():
                tests[present],win[present],_ = values(a[present,:n],q[present],counts[j-1])
            net = tests-cuts[j,2,:4]
            net[:,cuts[j,2,4:8].astype(bool)] = np.inf
            result = np.minimum(margin[:,None],np.maximum(result,np.minimum(win[:,None],net)))
    return result


def upper_cut(v,eligible,loss):
    if eligible.sum()<=loss:
        return np.inf
    # Equality passes. At most 'loss' values lie strictly below this positive cutoff.
    return np.sort(v[eligible])[loss]


def fit_entry(a,h,counts,cuts,global_cut):
    extra = np.zeros(11)
    audit = np.zeros((4,8),int)
    if not counts:
        return extra,audit
    n,start = h.shape[1],counts[-1]
    y = np.arange(len(h))%n
    old,new = y<start,y>=start
    neg_a,neg_h = a[old].copy(),h[old].copy()
    ind = np.arange(len(neg_h)),y[old]
    neg_a[ind] = neg_h[ind] = -np.inf
    negatives,win,_ = values(neg_a,neg_h,start)
    neg_eligible = ((transition.pool(neg_h)>=global_cut)&(win>=0))[:,None]
    neg_eligible = neg_eligible & (history(neg_a,neg_h,counts,cuts)<0)
    positives,win,winner = values(a[new],h[new],start)
    pos_eligible = ((transition.pool(h[new])>=global_cut)&(win>=0)&(winner==y[new]))[:,None]
    pos_eligible = pos_eligible & (history(a[new],h[new],counts,cuts)<0)
    k,loss = int(old.sum()//50),int(new.sum()//50)
    for i in range(4):
        ng,pg = neg_eligible[:,i],pos_eligible[:,i]
        cut,free = transition.event_cut(negatives[:,i],ng,k)
        if not free and i!=1:
            cut = min(cut,upper_cut(positives[:,i],pg,loss))
        extra[i],extra[i+4] = cut,free
        opened = int(ng.sum()) if free else int((negatives[ng,i]>=cut).sum())
        lost = 0 if free else int((positives[pg,i]<cut).sum())
        audit[i] = [old.sum(),ng.sum(),k,opened,new.sum(),pg.sum(),loss,lost]
        if (i==1 and opened>k) or (i!=1 and lost>loss):
            raise RuntimeError('Wrong budget priority')
    return extra,audit


class Admission(spectral.Spectral):
    @classmethod
    def register(cls,batch,previous=None,params=None):
        if batch.ndim!=4 or batch.shape[1:]!=(5,DEPTH,320) or len(batch)<2:
            raise ValueError('Invalid spectral batch')
        if previous is None:
            if params is None or params['table'].shape!=(4,139):
                raise ValueError('Missing spectral matching table')
            x,counts,cuts,audit = batch.copy(),[],np.empty((0,3,11)),[]
        else:
            if params is not None or not isinstance(previous,cls):
                raise ValueError('Wrong historical boundary')
            x = np.concatenate((previous.x,batch))
            counts,cuts,audit,params = previous.counts,previous.cuts,list(previous.audit),previous.params
        held = np.concatenate([spectral.heads(x[:,i],np.delete(x,i,axis=1),params)[[0,3]]
                               for i in range(5)],axis=1)
        rows = [transition.calibrate(h,counts,cuts[:,j])[0] for j,h in enumerate(held)]
        extra,diag = fit_entry(*held,counts,cuts,rows[1][0])
        return cls(x,counts+[len(x)],np.concatenate((cuts,np.array(rows+[extra])[None])),
                   np.stack(audit+[diag]),params)

    def margins(self,a,h):
        refs = [transition.replay(u,self.counts,self.cuts[:,j])[:,[0,7]] for j,u in enumerate((a,h))]
        return np.column_stack((*refs,history(a,h,self.counts,self.cuts)))

    def scores(self,q):
        a,h = spectral.heads(q,self.x,self.params)[[0,3]]
        return self.margins(a,h),np.column_stack((a,h))

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            if (str(f['version'])!=VERSION or f['support'].shape!=(f['counts'][-1],5,DEPTH,320)
                    or f['cuts'].shape!=(len(f['counts']),3,11)):
                raise ValueError('Incorrect admission snapshot')
            return cls(f['support'],f['counts'].tolist(),f['cuts'],f['audit'],dict(table=f['table']))


class Membership(BaseMembership):
    space,version,depth,arms,primary,backend = SPACE,VERSION,DEPTH,ARMS,PRIMARY,Admission

    def identity_scores(self,h,arm):
        return h.reshape(2,-1)[int(ARMS.index(arm)>=2)]
