"""Cross-fitted comparison of identity variation with within-device nuisance variation."""
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from .expansion import advance,innovation,mixture
from .verifier import unit

VERSION = 'osr-anonymous-covariance-v1'
ARMS = ('known','outside','known_quality','outside_quality',
        'outside_peak','quality_zero','known_update','outside_update')
PRIMARY = 'outside_update'
RANK = 24
QUIET = 16


def compact(features):
    """Eight fixed source projections, keeping the full active rank of each."""
    # Each block already lives on the unit sphere; do not normalize across packets.
    return unit(features[:,:8,:64]).reshape(len(features),-1)


def covariance(a,groups):
    _,index = np.unique(groups,return_inverse=True)
    means = np.zeros((index.max()+1,a.shape[1]))
    np.add.at(means,index,a)
    residual = a-(means/np.bincount(index)[:,None])[index]
    return residual.T@residual/(len(a)-len(means))


def split(i):
    # Input ordering has 24 labeled rows per class/receiver/day and 144 randomly
    # sampled OE rows per receiver/day. No hidden OE ordering or labels are used.
    return np.arange(i)%2


def fit_bank(labeled,aux,rx,y):
    """Learn directions on one physical half and estimate variances on the other."""
    if labeled.shape!=aux.shape or len(labeled)!=len(y) or len(rx)!=len(y):
        raise ValueError('Source roles do not align')
    groups = rx.astype(int)*6+y
    stats = []
    for fold in (0,1):
        a = split(len(rx))==fold
        w = covariance(labeled[a],groups[a])
        w2 = covariance(labeled[~a],groups[~a])
        stable = .85*w+.15*np.eye(len(w))*np.trace(w)/len(w)
        fitted = []
        for bank in (labeled,aux):
            s = covariance(bank[a],rx[a])
            values,vec = eigh(s,stable,check_finite=True)
            signal = np.argsort(-values)[:RANK]
            remaining = np.setdiff1d(np.arange(len(w)),signal)
            quiet = remaining[np.argsort(abs(values[remaining]-1.))[:QUIET]]
            v = vec[:,np.r_[signal,quiet]]
            hold = covariance(bank[~a],rx[~a])
            noise = np.maximum(np.sum(v*(w2@v),axis=0),1e-9)
            relative = np.sum(v*(hold@v),axis=0)/noise
            fitted.append((v/np.sqrt(noise),np.maximum(relative[:RANK]-1.,0.)))
        stats.append(fitted)
    return {'basis':np.asarray([[p[0] for p in f] for f in stats]),
            'prior':np.asarray([[p[1] for p in f] for f in stats])}


def project(x,params):
    return np.einsum('nd,fadt->nfat',compact(x),params['basis'],optimize=True)


def comparison(x,q,prior,weighted):
    """Marginalize latent transmitter means in each cross-fitted subspace."""
    c,k = x.shape[:2]
    center = x.mean((0,1))
    s = x-center
    z = q-center
    within = np.sum((s-s.mean(1,keepdims=True))**2,axis=(0,1))
    w = np.maximum((within+24.)/(c*(k-1)+24.),1e-8)
    def reliability(a):
        if not weighted:
            return np.ones_like(a[...,:1])
        # Tail energy is computed per physical observation, never relative to other queries.
        v = np.mean(a[...,RANK:]**2 / w[...,RANK:],axis=-1,keepdims=True)
        return np.clip(.5+.5*v,.5,2.5)
    weight = 1/reliability(s)
    inflation = reliability(z)
    w = w[...,:RANK]
    z = z[...,:RANK]
    denom = w+prior*weight.sum(1)
    mean = prior*np.sum(s[...,:RANK]*weight,axis=1)/denom
    post_var = prior*w/denom
    var = inflation[:,None]*w
    unknown = var+prior
    match = var+post_var
    lr = .5*np.sum(np.log(unknown/match)+z[:,None]**2/unknown-
                   (z[:,None]-mean)**2/match,axis=-1)
    return lr.mean(axis=2).transpose(2,0,1)


def scores_for(x,q,prior):
    known,oe = comparison(x,q,prior,False)
    weighted,external = comparison(x,q,prior,True)
    return np.column_stack([mixture(t) for t in (known,oe,weighted,external)]+
                           [external.max(1)]), (weighted,external)


class ContrastSpace:
    def __init__(self,x,counts,cuts,params):
        self.x,self.counts,self.cuts,self.params = x,counts,cuts,params

    @classmethod
    def register(cls,batch,previous=None,params=None):
        if batch.ndim!=4 or batch.shape[1:]!=(5,21,320) or not len(batch):
            raise ValueError('Five physical supports per added device required')
        if (previous is None)==(params is None):
            raise ValueError('Source subspaces must be supplied only at initialization')
        if previous is not None:
            params = previous.params
        fresh = project(batch.reshape(-1,21,320),params).reshape(len(batch),5,2,2,RANK+QUIET)
        if previous is None:
            x,counts,cuts = fresh,[],[]
        else:
            x = np.concatenate([previous.x,fresh])
            counts,cuts = previous.counts,previous.cuts.tolist()
        folds = [scores_for(np.delete(x,i,1),x[:,i],params['prior']) for i in range(5)]
        threshold = np.quantile(np.concatenate([r[0] for r in folds]),.05,axis=0)
        limits = [0.,0.]
        if counts:
            n = counts[-1]
            for j in (0,1):
                other = np.concatenate([r[1][j][:n] for r in folds])
                limits[j] = np.quantile(innovation(other,n)[0],.98,method='higher')
        return cls(x,counts+[len(x)],np.asarray(cuts+[np.r_[threshold,limits].tolist()]),params)

    def scores(self,q):
        return self.projected_scores(project(q,self.params))

    def projected_scores(self,q):
        guards = [None,None]
        for i,n in enumerate(self.counts):
            current,banks = scores_for(self.x[:n],q,self.params['prior'])
            values = current-self.cuts[i,:5]
            for j,model in enumerate(banks):
                if i==0:
                    guards[j] = values[:,2+j]
                else:
                    d,win = innovation(model,self.counts[i-1])
                    guards[j] = advance(guards[j],values[:,2+j],win,d-self.cuts[i,5+j],'conditional')
        return np.column_stack([values,current[:,3],*guards]),np.column_stack(banks)

    def verify_one(self,feature,candidate,arm=PRIMARY):
        if not 0<=candidate<len(self.x):
            raise ValueError('Unregistered candidate')
        scores,h = self.scores(feature[None])
        margin = float(scores[0,ARMS.index(arm)])
        return dict(candidate=int(candidate),accepted=margin>=0,margin=margin,
                    evidence=h[0].tolist(),version=VERSION)

    def save(self,path):
        with Path(path).open('xb') as f:
            np.savez(f,version=VERSION,support=self.x,counts=self.counts,cuts=self.cuts,**self.params)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            if str(f['version'])!=VERSION or f['counts'][-1]!=len(f['support']):
                raise ValueError('Wrong contrast model')
            return cls(f['support'],f['counts'].tolist(),f['cuts'],dict(basis=f['basis'],prior=f['prior']))
