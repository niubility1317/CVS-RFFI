"""Learn cross-day match odds only on source L_s. Offline weights have no stored exemplars."""
from pathlib import Path

import numpy as np

from .expansion import features,mixture,innovation,advance
from .verifier import unit

VERSION = 'osr-transfer-1'
PRIMARY = 'transfer_guard'
ARMS = ('linear','neural','peak','cohort','matched','source_fixed','transfer_guard','transfer_add')


def relations(q,bank):
    """q: [N,V,D], bank: [C,5,V,D]. Identity-symmetric pair measurements."""
    sim = np.einsum('nvd,ckvd->nckv',q,bank,optimize=True)
    dispersion = 1.-(bank.mean(1)**2).sum(2)
    mean = sim.mean(2)
    return np.concatenate([mean,sim.max(2),sim.std(2),np.broadcast_to(dispersion,mean.shape),
                           (1.-mean)/(.03+dispersion)],axis=-1)


def paired(q,sets):
    """Memory-bounded diagonal of relations, for training only."""
    sim = np.einsum('nvd,nkvd->nkv',q,sets)
    dispersion = 1.-(sets.mean(1)**2).sum(2)
    mean = sim.mean(1)
    return np.concatenate([mean,sim.max(1),sim.std(1),dispersion,(1.-mean)/(.03+dispersion)],1)


def classify(a,state):
    z = (a-state['mu'])/state['sd']
    linear = (z@state['lin_w'].T+state['lin_b'])[...,0]
    for i in [0,2,4]:
        z = z@state[f'w{i}'].T+state[f'b{i}']
        if i!=4:
            z = np.maximum(z,0.)
    return linear,z[...,0]


def evidence(a,b):
    c = b.shape[1]
    # Normalize against other current matches from this same packet only.
    h = np.sort(b,axis=1)
    standardized = (h[:,-1]-np.median(h,axis=1))/np.maximum(.5,h.std(1))
    return np.column_stack([mixture(a),mixture(b),b.max(1),standardized,
                            mixture(b)+.5*(h[:,-1]-h[:,-2])])


class Transfer:
    def __init__(self,x,counts,cuts,params):
        self.x,self.counts,self.cuts,self.params = x,counts,cuts,params

    @classmethod
    def register(cls,batch,previous=None,params=None):
        fresh = unit(batch)
        if fresh.ndim!=4 or fresh.shape[1:]!=(5,21,320) or not len(fresh):
            raise ValueError('Wrong transfer support')
        if previous is None:
            if params is None:
                raise ValueError('Frozen source match model required')
            x,counts,cuts = fresh,[],[]
        else:
            if params is not None:
                raise ValueError('Pair model frozen during enrollment')
            x = np.concatenate([previous.x,fresh])
            counts,cuts,params = previous.counts,previous.cuts.tolist(),previous.params
        # Four remaining samples in the true class, four in each competitor.
        a,b = [np.concatenate(parts) for parts in zip(*[
            classify(relations(x[:,i],np.delete(x,i,axis=1)),params) for i in range(5)])]
        pos = evidence(a,b)
        cut = np.quantile(pos,.05,axis=0)
        d = 0.
        if counts:
            prev = counts[-1]
            held = b[np.tile(np.arange(len(x))<prev,5)]
            d = float(np.quantile(innovation(held,prev)[0],.98,method='higher'))
        return cls(x,counts+[len(x)],np.asarray(cuts+[np.r_[cut,d].tolist()]),params)

    def scores(self,q):
        a,b = classify(relations(unit(q),self.x),self.params)
        h = evidence(a,b)
        for i,n in enumerate(self.counts):
            margin = mixture(b[:,:n])-self.cuts[i,1]
            if i==0:
                guard = additive = margin
            else:
                d,win = innovation(b[:,:n],self.counts[i-1])
                guard = advance(guard,margin,win,d-self.cuts[i,-1],'conditional')
                additive = advance(additive,margin,win,d-self.cuts[i,-1],'additive')
        scores = np.column_stack([h-self.cuts[-1,:5],h[:,1],guard,additive])
        return scores,np.column_stack([h,b])

    def verify_one(self,feature,candidate,arm=PRIMARY):
        if not 0<=candidate<len(self.x):
            raise ValueError('Unknown candidate')
        score,h = self.scores(feature[None])
        s = float(score[0,ARMS.index(arm)])
        return dict(candidate=int(candidate),accepted=s>=0,margin=s,evidence=h[0].tolist(),version=VERSION)

    def save(self,path):
        with Path(path).open('xb') as f:
            np.savez(f,version=VERSION,support=self.x,counts=self.counts,cuts=self.cuts,**self.params)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            if str(f['version'])!=VERSION or f['counts'][-1]!=len(f['support']):
                raise ValueError('Invalid transfer state')
            params = {k:f[k] for k in f.files if k not in {'version','support','counts','cuts'}}
            return cls(f['support'],f['counts'].tolist(),f['cuts'],params)
