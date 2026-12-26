"""Cross-day verification using a held-out preamble segment and a short relative filter."""
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .expansion import features as original, advance, innovation, mixture
from .exposure import evaluate
from .transfer import relations

VERSION = 'osr-preamble-1'
ARMS = ('offset','scalar','fir','base','base_offset','base_tail','offset_update','tail_update')
PRIMARY = 'tail_update'


def features(mapped,orbit,iq):
    # Real and imaginary parts must retain their relative amplitudes and phase.
    return np.concatenate([original(mapped,orbit,iq),np.pad(iq,((0,0),(0,0),(0,64)))],axis=1)


def align(iq):
    x = iq[:,0,:256].astype(np.float64)+1j*iq[:,1,:256]
    t = x[:,20:180].reshape(-1,8,20)
    scale = np.mean(abs(t)**2,axis=(1,2))**.5
    if not np.isfinite(x).all() or np.any(scale<1e-9):
        raise ValueError('Unusable preamble')
    step = np.angle((t[:,1:]*t[:,:-1].conj()).sum((1,2)))
    u = t*np.exp(-1j*step[:,None,None]*np.arange(8)[None,:,None])
    residual = np.angle((u*u.mean(1,keepdims=True).conj()).sum(2))
    slope = step + residual@(np.arange(8)-3.5)/42.
    return x*np.exp(-1j*slope[:,None]*np.arange(256)/20)/scale[:,None],slope


def error(bank,q,width):
    """Fit on 20:180, predict 204:252. No test-window sample enters the fit."""
    k = width//2
    windows = np.lib.stride_tricks.sliding_window_view(bank,width,axis=1)
    design = windows[:,20-k:180-k]
    gram = design.conj().transpose(0,2,1)@design
    rhs = design.conj().transpose(0,2,1)@q[:,20:180].T
    taps = np.linalg.solve(gram+.03*160*np.eye(width),rhs)
    held = windows[:,204-k:252-k]@taps
    a = q[:,204:252].T
    mse = np.mean(abs(held-a)**2,axis=1)
    return (mse/np.maximum(np.mean(abs(a)**2,axis=0),1e-9)).T


def measurements(q,x,params):
    c,k = x.shape[:2]
    wave,omega = align(q[:,-2:])
    ref,angle = align(x[:,:,-2:].reshape(c*k,2,320))
    gap = abs(np.angle(np.exp(1j*(omega[:,None]-angle))))
    def summarize(delta):
        h = np.log(1e-4+delta).reshape(len(q),c,k)
        return np.stack([h.min(2),h.mean(2),np.median(h,axis=2)],axis=2)
    def residual(length):
        return .5*(error(ref,wave,length)+error(wave,ref,length).T)
    a,b = evaluate(relations(q[:,:21],x[:,:,:21]),params)
    return np.concatenate([summarize(gap),summarize(residual(1)),summarize(residual(5)),
                           a[...,None],b[...,None]],axis=2)


def logistic(z,y):
    n,c,d = z.shape
    true = y[:,None]==np.arange(c)
    weights = np.where(true,.5,.5/(c-1))/n
    ans = []
    subsets = [[0,1,2],[3,4,5],[6,7,8],[9,10],[0,1,2,9,10],[0,1,2,6,7,8,9,10]]
    for ix in subsets:
        part = z[:,:,ix]
        mu = part.mean((0,1))
        sd = np.maximum(part.std((0,1)),1e-5)
        design = (part-mu)/sd
        def loss(t):
            p = design@t[:-1]+t[-1]
            value = np.sum(weights*np.logaddexp(0,np.where(true,-p,p)))+.005*(t[:-1]@t[:-1])
            grad = weights*(expit(p)-true)
            return value,np.r_[np.einsum('nc,ncd->d',grad,design)+.01*t[:-1],grad.sum()]
        r = minimize(loss,np.zeros(len(ix)+1),method='L-BFGS-B',jac=True)
        if not r.success:
            raise RuntimeError(r.message)
        a = np.zeros(d+1)
        a[ix] = r.x[:-1]/sd
        a[-1] = r.x[-1]-a[ix]@mu
        ans.append(a)
    return np.stack(ans)


def source_fit(x,rx,day,y,params):
    if 8 in rx or len(y)!=1728:
        raise ValueError('Only four training receivers are allowed')
    tasks,targets = [],[]
    for r in np.unique(rx):
        for d in np.unique(day):
            ref = np.stack([np.flatnonzero((rx==r)&(day==d)&(y==i)) for i in range(6)])
            probes = np.flatnonzero((rx==r)&(day!=d))
            if ref.shape!=(6,24) or len(probes)!=288:
                raise ValueError('Source support and probe counts differ')
            for j in (0,5):
                tasks.append(measurements(x[probes],x[ref[:,j:j+5]],params))
                targets.append(y[probes])
    return logistic(np.concatenate(tasks),np.concatenate(targets))


def logits(q,x,params):
    a = measurements(q,x,params)
    w = params['coeff']
    return np.moveaxis(a@w[:,:-1].T+w[:,-1],-1,0)


class Preamble:
    def __init__(self,x,counts,cuts,params):
        self.x,self.counts,self.cuts,self.params = x,counts,cuts,params

    @classmethod
    def register(cls,batch,previous=None,params=None):
        if batch.ndim!=4 or batch.shape[1:]!=(5,23,320) or not len(batch):
            raise ValueError('Expected five observations with full IQ')
        if previous is None:
            if params is None:
                raise ValueError('Frozen cross-day coefficients required')
            x,counts,cuts = batch.copy(),[],[]
        else:
            if params is not None:
                raise ValueError('Cannot change coefficients at enrollment')
            params,counts,cuts = previous.params,previous.counts,previous.cuts.tolist()
            x = np.concatenate([previous.x,batch])
        held = np.concatenate([logits(x[:,i],np.delete(x,i,axis=1),params) for i in range(5)],axis=1)
        current = [np.quantile(mixture(h),.05) for h in held]
        for h in held[4:]:
            if counts:
                last = counts[-1]
                old = h[np.tile(np.arange(len(x))<last,5)]
                current.append(np.quantile(innovation(old,last)[0],.98,method='higher'))
            else:
                current.append(0.)
        return cls(x,counts+[len(x)],np.array(cuts+[current]),params)

    def scores(self,q):
        values = logits(q,self.x,self.params)
        scores = [mixture(h)-self.cuts[-1,j] for j,h in enumerate(values)]
        for j in (4,5):
            for i,n in enumerate(self.counts):
                h = values[j,:,:n]
                now = mixture(h)-self.cuts[i,j]
                if not i:
                    gate = now
                else:
                    delta,win = innovation(h,self.counts[i-1])
                    gate = advance(gate,now,win,delta-self.cuts[i,j+2],'conditional')
            scores.append(gate)
        return np.column_stack(scores),np.column_stack(values)

    def verify_one(self,feature,candidate,arm=PRIMARY):
        if not 0<=candidate<len(self.x):
            raise ValueError('Unregistered candidate')
        scores,evidence = self.scores(feature[None])
        margin = float(scores[0,ARMS.index(arm)])
        return dict(candidate=int(candidate),margin=margin,accepted=margin>=0,
                    version=VERSION,evidence=evidence[0].tolist())

    def save(self,path):
        with Path(path).open('xb') as f:
            np.savez(f,version=VERSION,support=self.x,cuts=self.cuts,counts=self.counts,**self.params)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            if str(f['version'])!=VERSION or f['counts'][-1]!=len(f['support']):
                raise ValueError('Invalid preamble state')
            return cls(f['support'],f['counts'].tolist(),f['cuts'],
                       {k:f[k] for k in f.files if k not in {'version','support','counts','cuts'}})
