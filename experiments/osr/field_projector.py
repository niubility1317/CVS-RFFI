"""Cross-field projectors: common complex gain cancels at each frequency bin."""
from functools import cached_property
import numpy as np
from scipy.special import logsumexp

from . import band_span,branch_correlation as branch,cohort_offset as base,crossfield
from .branch_correlation import encode
from .partial_identity import responses
from .spectral import ACTIVE

VERSION='osr-field-projector-1'
SPACE=branch.SPACE+'-field20'
DEPTH=branch.DEPTH+2
ARMS=('quartet','peak_event','weighted','pa_event',
      'exact_offset','field_power','field_cross','field_full')
PRIMARY='field_full'


def pack(v):
    if v.ndim!=3 or v.shape[1:]!=(3,len(ACTIVE)) or not np.isfinite(v).all():
        raise ValueError('Expected three fields on the same tones')
    unit=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1.e-12)
    i,j=np.triu_indices(3,1)
    upper=unit[:,i]*unit[:,j].conj()
    # This real vectorization preserves the Frobenius inner product.
    vector=np.concatenate((abs(unit)**2,np.sqrt(2.)*upper.real,np.sqrt(2.)*upper.imag),axis=1)
    return vector.reshape(len(v),-1)


def descriptor(iq,delay):
    parts=crossfield.fields(iq,delay)
    x=parts[:,:48]+1j*parts[:,48:96]
    windows=np.stack((x[:,:20],x[:,20:40],x[:,28:48]),axis=1)
    tones=np.fft.fft(windows,axis=2)[:,:,ACTIVE]
    return np.pad(pack(tones),((0,0),(0,320-9*len(ACTIVE)))).astype('f')


def extract(raw,restored,encoder):
    return np.concatenate((base.extract(raw,restored,encoder),descriptor(raw,24)[:,None],
                           descriptor(restored,0)[:,None]),axis=1)


def grams(a,b):
    def flatten(x,lo,hi):
        return x[:,-2:,lo:hi].reshape(len(x),-1).astype(float)
    products=[]
    for lo,hi in [(0,3*len(ACTIVE)),(3*len(ACTIVE),9*len(ACTIVE))]:
        u=flatten(a,lo,hi)
        v=u if a is b else flatten(b,lo,hi)
        products.append((u@v.T,(u*u).sum(1)))
    return tuple(np.stack((x,y,x+y)) for x,y in zip(*products,strict=True))


def calibration(K):
    """Leave each TX entirely outside the metric. Match unknown and true-pair library sizes."""
    if K.ndim!=3 or K.shape[0]!=3 or K.shape[1]!=K.shape[2] or K.shape[1]%5 or K.shape[1]<20:
        raise ValueError('Invalid field bank')
    ix=np.arange(K.shape[1]).reshape(-1,5)
    positive,negative=[],[]
    for f in range(5):
        q=ix[:,f]
        train=np.delete(ix,f,axis=1)
        for j in range(len(ix)):
            keep=np.delete(np.arange(len(ix)),j)
            s=train[keep].ravel()
            models=band_span.fit(K[:,s][:,:,s],4)
            z=responses(models,K[:,q][:,:,s],K[:,q,q])
            positive.append(z[keep,:,np.arange(len(keep))])
            negative.append(z[j].T)
    a,b=np.concatenate(positive),np.concatenate(negative)
    var=(a.var(0)+b.var(0))/2.
    slope=np.divide(a.mean(0)-b.mean(0),var,out=np.zeros_like(var),where=var>1.e-12)
    return np.stack((a.mean(0),b.mean(0),slope))


def adjust(control,h,z,rule):
    if z.shape!=(len(h),3,h.shape[1]) or rule.shape!=(3,3) or not np.isfinite(z).all():
        raise ValueError('Unmatched three-channel response')
    y=z*rule[2,:,None]
    joint=logsumexp(h[:,None,:]+y,axis=2)
    random=logsumexp(h,axis=1)[:,None]+logsumexp(y,axis=2)-np.log(h.shape[1])
    return np.column_stack((control,control[:,None]+np.tanh(.5*(joint-random))))


class Fields(base.Offset):
    version,depth=VERSION,DEPTH
    kernel=staticmethod(grams)

    @cached_property
    def bank(self):
        return self.x.reshape(-1,self.depth,320)

    @cached_property
    def gram(self):
        return self.kernel(self.bank,self.bank)[0]

    @cached_property
    def models(self):
        return band_span.fit(self.gram,5)

    @classmethod
    def register(cls,batch,previous=None,params=None):
        state=super().register(batch,previous,params)
        state.params[f'field_{len(state.x)}']=calibration(state.gram)
        return state

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                value=f[f'field_{n}']
                if value.shape!=(3,3) or not np.isfinite(value).all():
                    raise ValueError('Invalid field comparison rule')
                state.params[f'field_{n}']=value
        return state

    def full(self,q):
        prior,h,w=super().trace(q)
        n=len(self.x)
        z=responses(self.models,*self.kernel(q,self.bank))
        update=adjust(prior[:,6],h[:,n:2*n],z,self.params[f'field_{n}'])
        return np.column_stack((prior[:,:4],update)),h,w,z

    def trace(self,q):
        return self.full(q)[:3]


class Membership(base.Membership):
    version,space,depth,arms,primary,backend=VERSION,SPACE,DEPTH,ARMS,PRIMARY,Fields

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
