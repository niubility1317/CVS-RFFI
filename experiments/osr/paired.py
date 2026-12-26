"""Equal-size leave-device episodes fitted at enrollment. No traffic statistics."""
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax

from .expansion import mixture, innovation, advance
from .exposure import evaluate
from .transfer import relations, classify
from .verifier import unit

VERSION = 'osr-omission-1'
PRIMARY = 'omission_update'
ARMS = ('uniform','pairwise','omission','omission_zero','omission_peak',
        'pair_update','omission_update','omission_add')


def measures(q,bank,params):
    # Each column depends solely on the packet and ONE enrolled class.
    def source(prefix):
        return {k[len(prefix):]:v for k,v in params.items() if k.startswith(prefix)}
    a = relations(q,bank)
    learned = np.stack((*classify(a,source('r05_')),*evaluate(a,source('r08_'))),axis=-1)
    return np.concatenate((learned,a[...,:21]),axis=-1)


def objective(theta,x,y,omit):
    """Equal positive/negative weight per probe. y indexes the removed negative class."""
    n,c = x.shape[:2]
    h = x@theta[:-1]+theta[-1]
    idx = np.arange(n)
    true = y[:,None]==np.arange(c)
    if omit:
        # The jth library contains every identity except j, including y iff j!=y.
        reduced = np.where(np.eye(c,dtype=bool)[None],-np.inf,h[:,None,:])
        v = logsumexp(reduced,axis=2)-np.log(c-1)
        target = ~true
    else:
        v,target = h,true
    weights = np.where(true,.5,.5/(c-1))/n
    loss = (weights*np.logaddexp(0.,np.where(target,-v,v))).sum()
    grad = weights*(expit(v)-target)
    if omit:
        grad = (grad[:,:,None]*softmax(reduced,axis=2)).sum(1)
    loss += .2*np.mean(logsumexp(h,axis=1)-h[idx,y]) + .05*(theta[:-1]@theta[:-1])
    grad += .2*(softmax(h,axis=1)-true)/n
    return loss,np.r_[np.einsum('nc,ncd->d',grad,x)+.1*theta[:-1],grad.sum()]


def train(z):
    n,c,d = z.shape
    y = np.arange(n)%c
    outside = z[y[:,None]!=np.arange(c)]
    mu = outside.mean(0)
    sd = np.maximum(outside.std(0),1e-5)
    x = (z-mu)/sd
    weights = [np.r_[np.full(d,1/np.sqrt(d)),0.]]
    for omit in (False,True):
        result = minimize(objective,np.zeros(d+1),args=(x,y,omit),method='L-BFGS-B',jac=True)
        if not result.success:
            raise RuntimeError(result.message)
        weights.append(result.x)
    # Export as a single affine transformation per arm. Never center using a query batch.
    w = np.array(weights)[:,:-1]/sd
    return np.column_stack([w,np.array(weights)[:,-1]-w@mu])


def apply(z,table):
    return np.moveaxis(z@table[:,:-1].T+table[:,-1],-1,0)


def fit(x,params,last):
    # Outer validation probes do not occur in any inner probe or inner reference.
    c,k = x.shape[:2]
    folds,held = [],[]
    for i in range(k):
        bank = np.delete(x,i,axis=1)
        validation = measures(x[:,i],bank,params)
        inner = np.concatenate([measures(bank[:,j],np.delete(bank,j,axis=1),params)
                                for j in range(k-1)])
        folds.append(validation)
        held.append(apply(validation,train(inner)))
    u,p,m = np.concatenate(held,axis=1)
    cut = [np.quantile(a,.05) for a in (mixture(u),mixture(p),mixture(m),m.max(1))]
    for a in (p,m):
        old = a[np.tile(np.arange(c)<last,k)]
        cut.append(np.quantile(innovation(old,last)[0],.98,method='higher') if last else 0.)
    return train(np.concatenate(folds)),cut


class Paired:
    def __init__(self,x,counts,cuts,tables,params):
        self.x,self.counts,self.cuts,self.tables,self.params = x,counts,cuts,tables,params

    @classmethod
    def register(cls,batch,previous=None,params=None):
        fresh = unit(batch)
        if fresh.ndim!=4 or fresh.shape[1:]!=(5,21,320) or not len(fresh):
            raise ValueError('Expected C x 5 x 21 x 320 registration')
        if previous is None:
            if params is None or len(fresh)<3:
                raise ValueError('Two frozen sources and at least three devices required')
            x,counts,cuts,tables = fresh,[],[],[]
        else:
            if params is not None:
                raise ValueError('Source model change during registration')
            x = np.concatenate([previous.x,fresh])
            params,counts = previous.params,previous.counts
            cuts,tables = previous.cuts.tolist(),list(previous.tables)
        table,cut = fit(x,params,counts[-1] if counts else 0)
        return cls(x,counts+[len(x)],np.array(cuts+[cut]),np.array(tables+[table]),params)

    def scores(self,q):
        z = measures(unit(q),self.x,self.params)
        for i,n in enumerate(self.counts):
            u,p,m = apply(z[:,:n],self.tables[i])
            cut = self.cuts[i]
            pair = mixture(p)-cut[1]
            match = mixture(m)-cut[2]
            if i==0:
                guarded_pair = pair
                guarded_match = additive = match
            else:
                last = self.counts[i-1]
                delta,win = innovation(p,last)
                guarded_pair = advance(guarded_pair,pair,win,delta-cut[4],'conditional')
                delta,win = innovation(m,last)
                guarded_match = advance(guarded_match,match,win,delta-cut[5],'conditional')
                additive = advance(additive,match,win,delta-cut[5],'additive')
        return np.column_stack((mixture(u)-cut[0],pair,match,mixture(m),m.max(1)-cut[3],
                                guarded_pair,guarded_match,additive)),m

    def verify_one(self,feature,candidate,arm=PRIMARY):
        if not 0<=candidate<len(self.x):
            raise ValueError('Unregistered candidate')
        score,h = self.scores(feature[None])
        s = float(score[0,ARMS.index(arm)])
        # Proxies under the omission fit's balanced prior, not traffic probabilities.
        known = float(expit(mixture(h)[0]))
        correct = known*float(softmax(h[0])[candidate])
        return dict(candidate=int(candidate),accepted=s>=0,margin=s,version=VERSION,
                    omission_proxy=dict(correct=correct,wrong=known-correct,unknown=1-known),
                    evidence=h[0].tolist())

    def save(self,path):
        with Path(path).open('xb') as f:
            np.savez(f,version=VERSION,support=self.x,counts=self.counts,cuts=self.cuts,
                     tables=self.tables,**self.params)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as a:
            counts = a['counts'].tolist()
            if (str(a['version'])!=VERSION or counts[-1]!=len(a['support'])
                    or a['tables'].shape!=(len(counts),3,26) or a['cuts'].shape!=(len(counts),6)):
                raise ValueError('Invalid omission state')
            return cls(a['support'],counts,a['cuts'],a['tables'],
                       {k:a[k] for k in a.files if k.startswith(('r05_','r08_'))})
