"""Empirical Bayes and held-device verification, independent of the R42 winner."""
from pathlib import Path

import numpy as np

from .verifier import unit

VERSION = 'osr-gallery-1'
ARMS = ('bayes_id','bayes_pool','pair_max','pair_mix','local_tail','frozen','global','open_update')
PRIMARY = 'open_update'


def views(mapped, orbit):
    """Eight CCA views and eight native phase-ensemble views, before classifier fusion."""
    out = []
    for features in (mapped,orbit):
        parts = [features[k] for k in ('z_id','fft','t_emb','f_emb','pa_local')]
        parts += list(np.split(features['sig_views'],3,axis=1))
        for p in parts:
            a = unit(p)
            out.append(np.pad(a,((0,0),(0,320-a.shape[1]))))
    return np.stack(out,1)


def lda(pos,neg):
    """Equal-prior Gaussian discriminant with pooled, diagonally shrunk scatter."""
    mu = .5*(pos.mean(0)+neg.mean(0))
    a,b = pos-pos.mean(0),neg-neg.mean(0)
    cov = .5*(a.T@a/len(a)+b.T@b/len(b))
    scale = np.maximum(np.diag(cov),1e-8)
    w = np.linalg.solve(.5*cov+.5*np.diag(scale),pos.mean(0)-neg.mean(0))
    # Avoid artificial certainty for few, highly correlated blocks.
    return w/max(1.,np.sqrt(w@cov@w)/3.),mu


class Predictive:
    def __init__(self,x):
        c,k = x.shape[:2]
        self.means = x.mean(1)
        self.origin = self.means.mean(0)
        residual = x - self.means[:,None]
        self.within = (residual**2).sum((0,1,3))/(c*(k-1))
        scatter = ((self.means-self.origin)**2).sum((0,2))/(c-1)
        w = np.maximum(self.within,1e-7)
        b = np.maximum(scatter-w/k,0)
        alpha = b/(b+w/k)
        self.post = (self.means-self.origin)*alpha[None,:,None]
        self.total = w+b
        self.pred = w*(1+alpha/k)
        self.align = unit(self.means-self.origin)
        self.spread = (residual**2).sum((1,3))/(k-1)/w

    def pair(self,q):
        z = q-self.origin
        dot = np.einsum('nvd,cvd->ncv',z,self.post,optimize=True)
        norm = (z*z).sum(2)[:,None,:]
        dist = norm+(self.post**2).sum(2)[None,:,:]-2*dot
        lr = .5*(np.log(self.total/self.pred)+norm/self.total-dist/self.pred)
        direction = np.einsum('nvd,cvd->ncv',unit(z),self.align,optimize=True)
        # Identity agreement after factoring out query norm, plus support uncertainty.
        similarity = np.einsum('nvd,cvd->ncv',q,self.means,optimize=True)
        offset = (1-similarity)/np.maximum(self.within,1e-7)
        return np.concatenate((lr,direction,-offset/np.sqrt(.5+.5*self.spread)),2)


class Library:
    def __init__(self,x):
        c,k = x.shape[:2]
        self.c = c
        pairs = np.concatenate([Predictive(np.delete(x,i,1)).pair(x[:,i]) for i in range(k)])
        hits = np.tile(np.eye(c,dtype=bool),(k,1))
        self.w,self.mid = lda(pairs[hits],pairs[~hits])
        train = (pairs-self.mid)@self.w
        # Other-device scores for each proposed identity. No query population statistics.
        null = train.T[~hits.T].reshape(c,-1)
        mass = null.shape[1]/(null.shape[1]+20)
        self.loc = mass*null.mean(1)+(1-mass)*null.mean()
        self.scale = np.maximum(np.sqrt(mass*null.var(1)+(1-mass)*null.var()),1e-6)
        self.geometry = Predictive(x)

    def evidence(self,q):
        pairs = self.geometry.pair(q)
        pair = (pairs-self.mid)@self.w
        tail = (pair-self.loc)/self.scale
        mixture = np.logaddexp.reduce(pair,axis=1)-np.log(self.c)
        top = np.sort(pair,axis=1)[:,-2:]
        peak = top[:,1]
        bayes = pairs[:,:,:16]
        # Maximum explanation, aggregate evidence, novelty under the class-specific null,
        # and separation from the next-best and typical gallery match.
        h = np.column_stack((mixture,peak,tail.max(1),peak-top[:,0],peak-pair.mean(1),
                            bayes.mean(2).max(1),bayes[:,:,0].max(1)))
        return h


class Gallery:
    def __init__(self,x,params=None):
        self.x = x
        self.lib = Library(x)
        if params is not None:
            self.w,self.mid,self.cuts,self.anchor,self.proxies = params

    @classmethod
    def register(cls,batch,previous=None):
        x = unit(batch)
        if x.ndim!=4 or x.shape[1]!=5 or x.shape[2]!=16:
            raise ValueError('Five independent 16-view supports per added class required')
        if previous is not None:
            x = np.concatenate([previous.x,x])
        c,k = x.shape[:2]
        if c<4:
            raise ValueError('Held-identity comparison needs a nontrivial gallery')
        obj = cls(x)
        pos = np.concatenate([Library(np.delete(x,i,1)).evidence(x[:,i]) for i in range(k)])
        neg = np.concatenate([Library(np.delete(x,j,0)).evidence(x[j]) for j in range(c)])
        obj.w,obj.mid = lda(pos,neg)
        positive = (pos-obj.mid)@obj.w
        negative = (neg-obj.mid)@obj.w
        # Coverage floor on support folds; diagnostic unknown proxy never uses evaluation records.
        base = np.quantile(pos[:,[6,5,1,0,2]],.05,axis=0)
        cut = np.quantile(positive,.05)
        obj.anchor = float(cut if previous is None else previous.anchor)
        # Recalibrate by the estimated tail of the best match without the true device.
        risk = np.quantile(negative,.90)
        update = min(risk,np.quantile(positive,.10))
        obj.cuts = np.r_[base,obj.anchor,cut,update]
        obj.proxies = np.array([np.mean(positive>=update),np.mean(negative<update),
                                np.mean(positive[:,None]>negative[None,:]),risk,cut])
        if not np.isfinite(obj.cuts).all():
            raise ValueError('Invalid calibration')
        return obj

    def scores(self,q):
        h = self.lib.evidence(unit(q))
        s = (h-self.mid)@self.w
        return np.column_stack((h[:,[6,5,1,0,2]],s,s,s))-self.cuts, h

    def verify_one(self,feature,candidate,arm=PRIMARY):
        if not 0<=candidate<len(self.x):
            raise ValueError('Not currently registered')
        scores,h = self.scores(feature[None])
        s = float(scores[0,ARMS.index(arm)])
        return dict(candidate=int(candidate),accepted=s>=0,margin=s,evidence=h[0].tolist(),version=VERSION)

    def save(self,path):
        with Path(path).open('xb') as f:
            np.savez(f,version=VERSION,support=self.x,w=self.w,mid=self.mid,cuts=self.cuts,
                     anchor=self.anchor,proxies=self.proxies)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            if str(f['version'])!=VERSION or f['cuts'].shape!=(len(ARMS),):
                raise ValueError('Wrong gallery model')
            return cls(f['support'],(f['w'],f['mid'],f['cuts'],float(f['anchor']),f['proxies']))
