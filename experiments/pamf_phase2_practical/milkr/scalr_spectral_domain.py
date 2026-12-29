"""R112. Whiten local spectral shapes with one target receiver's registered supports."""
from dataclasses import dataclass
import numpy as np

from .scalr_background import Background, compete
from .scalr_corroboration import preserve, rerank
from .scalr_subband import normalize, windows
from .scalr_wave import project


def unit(v):
    return v/np.linalg.norm(v,axis=-1,keepdims=True).clip(min=1.e-10)


def kernel(x,y):
    return np.minimum(1.,np.abs(x@y.conj().swapaxes(-2,-1))**2)**2


def moments(g,y):
    n=int(y.max())+1
    neg=y[:,None]!=np.arange(n)
    peaks=g.reshape(len(y),n,-1).max(2)
    values=peaks[neg].reshape(len(y),n-1)
    return values.mean(1),values.std(1).clip(1.e-8)


@dataclass(frozen=True)
class Bands:
    transform: np.ndarray
    weight: np.ndarray
    data: np.ndarray
    location: np.ndarray
    scale: np.ndarray
    groups: int

    @classmethod
    def fit(cls,w,y,mask):
        n=int(y.max())+1
        if (len(y)%n or not np.array_equal(y,np.repeat(np.arange(n),len(y)//n))
                or not np.array_equal(mask,np.isin(y,y[mask]))
                or len(np.unique(y[mask]))<2 or len(y)==n):
            raise ValueError('Use complete, balanced donor groups')
        a=w[:,mask]
        labels=y[mask]
        # Complex second moments; an arbitrary phase on any single packet cancels.
        cov=a.conj().swapaxes(1,2)@a/len(labels)
        lam,u=np.linalg.eigh(cov)
        reg=.1*lam.mean(1,keepdims=True)
        transform=u/np.sqrt(np.maximum(lam+reg,1.e-12))[:,None,:]
        data=unit(w@transform)
        g=kernel(data,data)
        same=(labels[:,None]==labels[None,:])&~np.eye(len(labels),dtype=bool)
        other=labels[:,None]!=labels[None,:]
        gram=g[:,mask][:,:,mask]
        hit,diff=gram[:,same],gram[:,other]
        gain=(hit.mean(1)-diff.mean(1)).clip(1.e-7)
        ratio=gain/(hit.var(1)+diff.var(1)+1.e-8)
        weight=ratio/ratio.sum()
        # Registration and background references always use the same full gallery.
        mu,sd=moments(np.einsum('b,bij->ij',weight,g),y)
        return cls(transform,weight,data,mu,sd,n)

    def match(self,q):
        k=kernel(unit(q@self.transform),self.data)
        m=np.einsum('b,bij->ij',self.weight,k)
        def peak(z):
            return z.reshape(len(z),self.groups,-1).max(2)
        return peak(m),peak((m-self.location)/self.scale),k


def refine(s,peak,*,scale=.25):
    """Only refine arrival rankings. Keep both group maxima and original names."""
    if s.shape[1]==6:
        return s.copy()
    out=s.copy()
    new=s[:,6:]+scale*normalize(peak)[:,6:]
    out[:,6:]=new-new.max(1,keepdims=True)+s[:,6:].max(1,keepdims=True)
    tie=s[:,:6].max(1)==s[:,6:].max(1)
    out[tie]=s[tie]
    return out


@dataclass(frozen=True)
class SpectralDomain(Background):
    filters: dict
    primary,direct_key,policy='spectral_domain','sd_direct','spectral112'

    @classmethod
    def fit(cls,previous):
        ref=Background.fit(previous)
        w=next(windows(ref.support[0]))
        y=previous.pair.raw.methods[-1].y
        keep=y<6
        bank=dict(full=Bands.fit(w,y,y>=0),initial=Bands.fit(w,y,keep))
        for i in (0,1):
            retained=keep&(y%2!=i)
            bank['sd_before'+str(i)]=Bands.fit(w,y,retained)
            bank['sd_after'+str(i)]=Bands.fit(w,y,retained|~keep)
        return cls(previous,ref.support,ref.stats,bank)

    def evaluate(self,a,b,full,native,*,controls=True):
        scores,aux=super().evaluate(a,b,full,native)
        q=next(windows(project(a['observed_iq'])))
        cut=self.previous.cut
        def calibrated(z):
            return compete(scores['guarded'],scores['guard_free'],z,aux['paired_z'],cut)
        base=self.filters['full']
        peak,z,grams=base.match(q)
        current=calibrated(z)
        raw_free=rerank(native,aux['subband_peak'],aux['direct_match'],scale=.5)
        raw=compete(scores['guard_direct'],raw_free,z,aux['direct_z'],cut)
        main=refine(current,peak)
        scores.update(spectral_domain=main,sd_direct=refine(raw,peak),sd_calibration=current,
                      sd_order=refine(scores['background'],peak),sd_guard=preserve(current,main,cut))
        if controls:
            mu,sd=moments(kernel(base.data,base.data).mean(0),self.previous.pair.raw.methods[-1].y)
            eq=grams.mean(0)
            pool=lambda t:t.reshape(len(t),base.groups,-1).max(2)
            scores['sd_uniform']=refine(calibrated(pool((eq-mu)/sd)),pool(eq))
            for name,op in self.filters.items():
                if name=='full':
                    continue
                top,standard,_=op.match(q)
                scores['sd_initial' if name=='initial' else name]=refine(calibrated(standard),top)
        aux.update(whitened_peak=peak,whitened_z=z,background_scores=scores['background'])
        return scores,aux
