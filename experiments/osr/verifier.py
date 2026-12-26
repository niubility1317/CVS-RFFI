"""Counterfactual support evidence for a frozen external identity candidate."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

VERSION = 'osr-schur-1'
ARMS = ('cosine','mahal','ratio','mixture','schur','robust_fixed','robust_global','robust_local')
PRIMARY = 'robust_local'
RIDGE = .10


def unit(x):
    x = np.asarray(x, np.float64)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or (norm < 1e-12).any():
        raise ValueError('Invalid descriptor')
    return x / norm


def descriptor(f):
    """C4 and C8, each half identity and half three SIG views. No batch statistics."""
    parts = []
    for prefix in ('C4_', ''):
        sig = f[prefix+'sig_views'].reshape(-1, 3, 112)[:, :, :64]
        parts += [unit(sig).reshape(-1,192) / np.sqrt(3), unit(f[prefix+'z_id'][:,:64])]
    return np.concatenate(parts, axis=1) / 2


def squared(x, y):
    return np.maximum(0., (x*x).sum(1)[:,None] + (y*y).sum(1) - 2*x@y.T)


class Geometry:
    def __init__(self, support):
        self.c, self.k, self.d = support.shape
        self.x = support.reshape(-1, self.d)
        self.mu = support.mean(axis=1)
        self.centers = unit(self.mu)
        residual = (support - self.mu[:,None]).reshape(-1, self.d)
        df = self.c*(self.k-1)
        # Shrinkage in observation space via Woodbury, shared across devices.
        self.within = (residual**2).sum()/df
        self.s2 = max(.5*self.within/self.d,1e-10)
        w = residual*np.sqrt(.5/df)
        self.project = np.linalg.solve(np.linalg.cholesky(w@w.T+self.s2*np.eye(len(w))), w)
        self.bg = self.x.mean(0)
        self.var = max(((self.x-self.bg)**2).sum()/(len(self.x)-1),1e-10)
        self.band = max(2*self.within,1e-8)
        kernel = np.exp(-squared(self.x,self.x)/self.band)
        self.inv = np.linalg.inv(kernel + RIDGE*np.eye(len(kernel)))
        self.blocks = np.stack([np.linalg.inv(self.inv[j:j+self.k,j:j+self.k])
                                for j in range(0,len(kernel),self.k)])

    def evaluate(self, q):
        cos = q@self.centers.T
        dist = squared(q,self.mu) - squared(q@self.project.T,self.mu@self.project.T)
        maha = -np.maximum(0.,dist)/(self.d*self.s2*(1+1/self.k))
        background = squared(q,self.bg[None])/self.var
        # Gaussian log density ratio per coordinate, omitting the constant common to all queries.
        ratio = .5*(maha+background)
        mixture = np.logaddexp.reduce(self.d*ratio,axis=1) / self.d - np.log(self.c)/self.d
        cross = np.exp(-squared(q,self.x)/self.band)
        beta = cross@self.inv
        v = 1+RIDGE-(beta*cross).sum(1)
        b = beta.reshape(-1,self.c,self.k)
        gain = np.einsum('bci,cij,bcj->bc', b, self.blocks, b)
        single = (beta**2/self.inv.diagonal()).reshape(b.shape).max(2)
        raw = np.log1p(np.maximum(gain,0.)/v[:,None])
        stable = np.log1p(np.maximum(gain-single,0.)/v[:,None])
        return dict(cosine=cos, mahal=maha, ratio=ratio, mixture=np.broadcast_to(mixture[:,None],cos.shape),
                    schur=raw, robust=stable)


@dataclass
class Verifier:
    support: np.ndarray
    thresholds: np.ndarray
    anchor: float

    def __post_init__(self):
        self.geometry = Geometry(self.support)

    @classmethod
    def register(cls, batch, previous=None):
        """Append C x K x D descriptors and rebuild from currently legal supports only."""
        batch = np.asarray(batch, np.float64)
        if batch.ndim!=3 or batch.shape[0]<1 or batch.shape[1]<3:
            raise ValueError('Need at least three independent observations per identity')
        x = unit(batch)
        if previous is not None:
            x = np.concatenate([previous.support,x])
        c,k,_ = x.shape
        folds = []
        for i in range(k):
            # Every held-out support is physically absent from that fit.
            g = Geometry(np.delete(x,i,axis=1))
            folds.append({key:np.diag(value) for key,value in g.evaluate(x[:,i]).items()})
        stats = {key:np.stack([f[key] for f in folds]) for key in folds[0]}
        cut = {key:float(np.quantile(v,.05)) for key,v in stats.items()}
        anchor = cut['robust'] if previous is None else previous.anchor
        # Shrink class scale deviations toward the library; ten pseudo-observations.
        r = stats['robust']
        local = cut['robust'] + k/(k+10)*(np.median(r,axis=0)-np.median(r))
        thresholds = np.stack([np.full(c,cut[key]) for key in ARMS[:5]]+
                              [np.full(c,anchor),np.full(c,cut['robust']),local])
        if not np.isfinite(thresholds).all():
            raise ValueError('Nonfinite support calibration')
        return cls(x,thresholds,anchor)

    def scores(self, q, candidate):
        q = unit(q)
        y = np.asarray(candidate)
        if q.ndim!=2 or y.shape!=(len(q),) or y.dtype.kind not in 'iu' or (y<0).any() or (y>=len(self.support)).any():
            raise ValueError('One current registered candidate required per record')
        e = self.geometry.evaluate(q)
        ix = np.arange(len(q)),y
        result = np.stack([e[key][ix] for key in ARMS[:5]]+[e['robust'][ix]]*3,axis=1)
        result -= self.thresholds[:,y].T
        # Candidate and all other registered classes vs the same broad density.
        lr = e['ratio'] * q.shape[1]
        own = lr[ix].copy()
        lr[ix] = -np.inf
        other = np.logaddexp.reduce(lr,axis=1)
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite evidence')
        return result, np.column_stack((own,other, e['mixture'][:,0]))

    def verify_one(self, feature, candidate, arm=PRIMARY):
        s, evidence = self.scores(np.asarray(feature)[None], [candidate])
        margin = float(s[0,ARMS.index(arm)])
        return dict(candidate=int(candidate), accepted=margin>=0, margin=margin,
                    evidence=evidence[0].tolist(), version=VERSION)

    def save(self, path):
        with Path(path).open('xb') as f:
            np.savez(f, version=VERSION, support=self.support, thresholds=self.thresholds, anchor=self.anchor)

    @classmethod
    def load(cls, path):
        with np.load(path,allow_pickle=False) as f:
            if str(f['version'])!=VERSION or f['thresholds'].shape!=(len(ARMS),len(f['support'])):
                raise ValueError('Wrong verifier schema')
            return cls(f['support'],f['thresholds'],float(f['anchor']))
