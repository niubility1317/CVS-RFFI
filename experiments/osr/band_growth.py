"""Marginal coverage supplied by the new TX block under one common kernel metric."""
from functools import cached_property

import numpy as np
from scipy.linalg import solve
from scipy.special import softmax

from . import band_span as span,cohort_offset as base
from .band_span import DEPTH, SPACE, extract, encode, grams

VERSION='osr-band-growth-1'
ARMS=('quartet','peak_event','weighted','pa_event',
      'exact_offset','current_level','prefix_gain','conditional_gain')
PRIMARY='conditional_gain'


class Growth:
    """Compare changing the entire geometry to conditioning on the old centers."""
    def __init__(self,K,k,old):
        self.start=old*k
        self.added=len(K)//k-old
        if old<2 or self.added<1:
            raise ValueError('Missing registration boundary')
        self.before=span.Span(K[:self.start,:self.start],k)
        self.after=span.Span(K,k)
        self.common=span.Span(K,k,anchor=old)
        A=self.common.normal
        self.inverse=solve(A[:old,:old],np.eye(old),assume_a='pos')

    def __call__(self,cross,diagonal):
        s=self.before(cross[:,:self.start],diagonal)
        t=self.after(cross,diagonal)
        coords,total=self.common.coordinates(cross,diagonal)
        h=coords[:,:len(self.inverse)]
        initial=((h@self.inverse)*h).sum(1)
        full=((coords@self.common.solve)*coords).sum(1)
        # Both ridge fits see the same metric, regularizer and coordinate origin.
        gain=(full-initial)/np.maximum(total-initial,1.e-10)
        return np.column_stack((t,(t-s)/self.added,np.clip(gain,0.,1.)/self.added))


def episodes(K,old):
    """Each new TX plays the absent device once, with old enrollment kept intact."""
    n=len(K)//5
    if K.shape!=(n*5,n*5) or n-old<2 or old<2:
        raise ValueError('Expected a five-shot gallery with at least two arrivals')
    index=np.arange(len(K)).reshape(n,5)
    for f in range(5):
        q=index[old:,f]
        keep=np.delete(index,f,axis=1)
        for i in range(old,n):
            b=np.delete(keep,i,axis=0).ravel()
            model=Growth(K[np.ix_(b,b)],4,old)
            yield i-old,model(K[np.ix_(q,b)],K[q,q])


def calibration(K,old):
    positives,negatives=[],[]
    for i,z in episodes(K,old):
        positives.append(np.delete(z,i,axis=0))
        negatives.append(z[i])
    a,b=np.concatenate(positives),np.stack(negatives)
    center=(a.mean(0)+b.mean(0))/2
    var=(a.var(0)+b.var(0))/2
    slope=np.divide(a.mean(0)-b.mean(0),var,out=np.zeros_like(var),where=var>1.e-12)
    return np.stack((center,slope))


def adjust(control,h,z,rule,old):
    if z.shape!=(len(control),3) or rule.shape!=(2,3) or not np.isfinite(z).all():
        raise ValueError('Invalid coverage gain')
    weight=softmax(h,axis=1)[:,old:].sum(1,keepdims=True)
    return np.column_stack((control,control[:,None]+weight*np.tanh(.5*(z-rule[0])*rule[1])))


class Gain(base.Offset):
    version,depth=VERSION,DEPTH

    @cached_property
    def bank(self):
        return self.x.reshape(-1,DEPTH,320)

    @cached_property
    def gram(self):
        return grams(self.bank,self.bank)[0][2]

    @cached_property
    def model(self):
        return Growth(self.gram,5,self.counts[-2])

    @classmethod
    def register(cls,batch,previous=None,params=None):
        state=super().register(batch,previous,params)
        if previous is not None:
            state.params[f'gain_{len(state.x)}']=calibration(state.gram,len(previous.x))
        return state

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as data:
            for n in state.counts[1:]:
                rule=data[f'gain_{n}']
                if rule.shape!=(2,3) or not np.isfinite(rule).all():
                    raise ValueError('Invalid stored gain calibration')
                state.params[f'gain_{n}']=rule
        return state

    correction=staticmethod(adjust)

    def combine(self,prior,h,z):
        n=len(self.x)
        if len(self.counts)==1:
            update=np.repeat(prior[:,6:7],4,axis=1)
        else:
            update=self.correction(prior[:,6],h[:,n:2*n],z,self.params[f'gain_{n}'],self.counts[-2])
        return np.column_stack((prior[:,:4],update))

    def full(self,q):
        prior,h,w=super().trace(q)
        if len(self.counts)==1:
            z=np.zeros((len(q),3))
        else:
            cross,diag=grams(q,self.bank)
            z=self.model(cross[2],diag[2])
        return self.combine(prior,h,z),h,w,z

    def trace(self,q):
        return self.full(q)[:3]


class Membership(span.Membership):
    version,arms,primary,backend=VERSION,ARMS,PRIMARY,Gain

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
