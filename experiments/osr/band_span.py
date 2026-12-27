"""Local spectral projectors and regularized coverage of the enrolled TX mean space."""
from functools import cached_property

import numpy as np
from scipy.linalg import solve

from . import branch_correlation as branch, cohort_offset as base
from .cohort_offset import encode

VERSION='osr-band-span-1'
SPACE=base.SPACE+'-band192'
DEPTH=branch.DEPTH+4
ARMS=('quartet','peak_event','weighted','pa_event',
      'exact_offset','raw_span','restored_span','dual_span')
PRIMARY='dual_span'


def spectrum(iq):
    """Keep only the central 192 bins of one current target observation."""
    if iq.ndim!=3 or iq.shape[1:]!=(2,256) or not np.isfinite(iq).all():
        raise ValueError('Expected individual received records')
    z=iq[:,0].astype(float)+1j*iq[:,1]
    f=np.fft.fftshift(np.fft.fft(z,norm='ortho'),axes=1)[:,32:-32]
    f=f/np.maximum(np.linalg.norm(f,axis=1,keepdims=True),1.e-12)
    return np.pad(np.stack((f.real,f.imag),axis=1),((0,0),(0,0),(0,128))).astype('f')


def extract(raw,restored,encoder):
    return np.concatenate((base.extract(raw,restored,encoder),spectrum(raw),spectrum(restored)),axis=1)


def windows(blocks):
    # Each window is invariant to a common unknown complex gain through its projector.
    z=blocks[:,0,:192].astype(float)+1j*blocks[:,1,:192]
    for width,cut in [(8,16),(16,0)]:
        part=z[:,cut:192-cut]
        x=np.lib.stride_tricks.sliding_window_view(part,width,axis=1)[:,::width//2]
        yield x/np.maximum(np.linalg.norm(x,axis=2,keepdims=True),1.e-10)


def kernel(a,b):
    K=0.
    diagonal=0.
    for u,v in zip(windows(a),windows(b),strict=True):
        cross=u.transpose(1,0,2)@v.conj().transpose(1,2,0)
        K+=.5*np.mean(np.abs(cross)**4,axis=0)
        diagonal+=.5*np.mean(np.square(np.abs(u)).sum(2)**4,axis=1)
    return K,diagonal


def grams(q,bank):
    raw=kernel(q[:,-4:-2],bank[:,-4:-2])
    rec=kernel(q[:,-2:],bank[:,-2:])
    return tuple(np.stack((a,b,.5*(a+b))) for a,b in zip(raw,rec,strict=True))


class Span:
    """Support-only ridge metric; center the probe with the current support mean."""
    def __init__(self,K,k,*,anchor=None):
        size=len(K)
        n=size//k
        if n*k!=size or n<2 or k<2 or K.shape!=(size,size):
            raise ValueError('Incomplete class blocks')
        self.anchor=size if anchor is None else anchor*k
        self.mean=K[:self.anchor].mean(0)
        self.level=self.mean[:self.anchor].mean()
        G=K-self.mean-self.mean[:,None]+self.level
        M=np.repeat(np.eye(n),k,axis=0)/k
        I=np.eye(size)
        R=I-k*M@M.T
        df=n*(k-1)
        scatter=R@G@R
        lam=max(np.trace(scatter)/df,1.e-10)
        self.L=R@solve(scatter+lam*I,R,assume_a='pos')
        B=G-G@self.L@G
        self.templates=(I-self.L@G)@M
        ridge=max(np.trace(R@B@R)/(df*k),1.e-10)
        self.normal=M.T@B@M+ridge*np.eye(n)
        self.solve=solve(self.normal,np.eye(n),assume_a='pos')

    def coordinates(self,cross,diag):
        mu=cross[:,:self.anchor].mean(1)
        h=cross-self.mean-mu[:,None]+self.level
        total=diag-2*mu+self.level-((h@self.L)*h).sum(1)
        return h@self.templates,total

    def __call__(self,cross,diag):
        s,total=self.coordinates(cross,diag)
        energy=((s@self.solve)*s).sum(1)
        return np.clip(energy/np.maximum(total,1.e-10),0.,1.)


def fit(K,k):
    return [Span(a,k) for a in K]


def project(models,cross,diag):
    return np.column_stack([model(q,d) for model,q,d in zip(models,cross,diag,strict=True)])


def episodes(K):
    if K.ndim!=3 or K.shape[0]!=3 or K.shape[1]!=K.shape[2] or K.shape[1]%5 or K.shape[1]<20:
        raise ValueError('Expected five supports per device')
    n=K.shape[1]//5
    index=np.arange(n*5).reshape(n,5)
    for f in range(5):
        q=index[:,f]
        keep=np.delete(index,f,axis=1)
        for i in range(n):
            s=np.delete(keep,i,axis=0).ravel()
            model=fit(K[:,s][:,:,s],4)
            yield i,project(model,K[:,q][:,:,s],K[:,q,q])


def calibration(K):
    positive,negative=[],[]
    for i,z in episodes(K):
        positive.append(np.delete(z,i,axis=0))
        negative.append(z[i])
    a,b=np.concatenate(positive),np.stack(negative)
    center=(a.mean(0)+b.mean(0))/2
    var=(a.var(0)+b.var(0))/2
    slope=np.divide(a.mean(0)-b.mean(0),var,out=np.zeros_like(var),where=var>1.e-12)
    return np.stack((center,slope))


def adjust(control,z,rule):
    if z.shape!=(len(control),3) or not np.isfinite(z).all() or rule.shape!=(2,3):
        raise ValueError('Invalid projection response')
    return np.column_stack((control,control[:,None]+np.tanh(.5*(z-rule[0])*rule[1])))


class Coverage(base.Offset):
    version,depth=VERSION,DEPTH

    @cached_property
    def bank(self):
        return self.x.reshape(-1,DEPTH,320)

    @cached_property
    def gram(self):
        return grams(self.bank,self.bank)[0]

    @cached_property
    def models(self):
        return fit(self.gram,5)

    @classmethod
    def register(cls,batch,previous=None,params=None):
        state=super().register(batch,previous,params)
        state.params[f'band_{len(state.x)}']=calibration(state.gram)
        return state

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as data:
            for n in state.counts:
                rule=data[f'band_{n}']
                if rule.shape!=(2,3) or not np.isfinite(rule).all():
                    raise ValueError('Invalid stored coverage rule')
                state.params[f'band_{n}']=rule
        return state

    def full(self,q):
        prior,h,w=super().trace(q)
        z=project(self.models,*grams(q,self.bank))
        update=adjust(prior[:,6],z,self.params[f'band_{len(self.x)}'])
        return np.column_stack((prior[:,:4],update)),h,w,z

    def trace(self,q):
        return self.full(q)[:3]


class Membership(base.Membership):
    version,space,depth,arms,primary,backend=VERSION,SPACE,DEPTH,ARMS,PRIMARY,Coverage

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
