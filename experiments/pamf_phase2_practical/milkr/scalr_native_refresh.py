"""Incremental scores from the native C8 PAMF representations of an enrolled receiver.

The additional metric uses only registered records. Raw IQ supplies both physical
kernels, regardless of which PAMF representation is being evaluated.
"""
from dataclasses import dataclass
import numpy as np

from . import scalr_rephase as phase
from .scalr_paired_metric import Metric,angle_kernel
from .scalr_spectral_domain import Bands,unit
from .scalr_subband import windows,normalize
from .scalr_wave import project


BLOCKS=('z_id','sig_views','t_emb','f_emb','pa_local')
BASE=('R42','R13','raw','pagr','mean','rank','dual','transfer','spectral_domain',
      'prefix_evidence','orig_direct','originals')
ARMS=(*BASE,'native_direct','native_six','native_add','native_minus','native_half',
      'native_double','native_raw','native_refresh')


def native(features):
    return tuple(np.asarray(features[k],dtype=np.float32) for k in BLOCKS)


def directions(features):
    blocks=[]
    for a in features:
        v=np.asarray(a,dtype=np.float64)
        if v.ndim!=2 or not np.isfinite(v).all() or (np.linalg.norm(v,axis=1)<1.e-10).any():
            raise ValueError('Invalid C8 feature block')
        blocks.append(unit(v))
    if len(blocks)!=len(BLOCKS):
        raise ValueError('Incomplete native descriptor')
    return tuple(blocks)


def adjust(base,change,scale=.25):
    """Update only the arrival rankings. Preserve both group maxima and original-label ties."""
    if base.shape!=change.shape or base.ndim!=2 or base.shape[1]<6:
        raise ValueError('Wrong number of registered names')
    out=base.copy()
    if base.shape[1]==6:
        return out
    peak=base[:,6:].max(1,keepdims=True)
    updated=base[:,6:]+scale*change[:,6:]
    out[:,6:]=(updated-updated.max(1,keepdims=True))+peak
    tie=base[:,:6].max(1)==peak[:,0]
    out[tie]=base[tie]
    return out


@dataclass(frozen=True)
class Centered:
    mean: tuple
    columns: tuple
    metric: Metric

    @classmethod
    def fit(cls,features,physical,y,donors):
        mean=tuple(v[donors].mean(0) for v in features)
        vectors=tuple(unit(v-m) for v,m in zip(features,mean,strict=True))
        native_gram=sum(v@v.T for v in vectors)/len(vectors)
        return cls(mean,vectors,Metric.fit(.5*(physical+native_gram),y,donors))

    def score(self,features,physical):
        g=sum(unit(x-m)@v.T for x,m,v in zip(features,self.mean,self.columns,strict=True))/len(features)
        return self.metric.evidence(.5*(physical+g))


@dataclass(frozen=True)
class Donors:
    profile: object
    lags: np.ndarray
    template: np.ndarray
    angles: np.ndarray
    width: float
    local: np.ndarray
    bands: Bands
    sides: tuple

    @classmethod
    def fit(cls,x,descriptors,y,mask):
        profile=phase.parent.Profile.fit(x[mask])
        lags,template=phase.correlations(x[mask],profile)
        angles=phase.transform(x,profile,lags,template)[0]
        i,j=np.triu_indices(len(y),1)
        keep=(y[i]==y[j])&mask[i]&mask[j]
        width=max(float(np.median(abs(angles[i[keep]]-angles[j[keep]]))),1.e-5)
        w=next(windows(x))
        bands=Bands.fit(w,y,mask)
        columns=w.conj().swapaxes(1,2)
        physical=cls.kernel(w,columns,bands,angles,angles,width)
        sides=tuple(Centered.fit(f,physical,y,mask) for f in descriptors)
        return cls(profile,lags,template,angles,width,columns,bands,sides)

    @staticmethod
    def kernel(w,local,bands,u,angles,width):
        plain=(abs(w@local)**4).mean(0)
        weighted=np.einsum('k,kij->ij',bands.weight,bands.match(w)[2])
        return (angle_kernel(u,angles,width)+plain+weighted)/3

    def evidence(self,x,w,descriptors):
        u=phase.transform(x,self.profile,self.lags,self.template)[0]
        g=self.kernel(w,self.local,self.bands,u,self.angles,self.width)
        return tuple(side.score(f,g) for side,f in zip(self.sides,descriptors,strict=True))


@dataclass(frozen=True)
class Registration:
    names: tuple
    ids: tuple
    split: str
    iq: np.ndarray
    features: tuple
    full: Donors
    initial: Donors

    @classmethod
    def build(cls,names,ids,split,iq,features):
        names,ids=tuple(names),tuple(ids)
        n=len(names)
        if (n not in (6,11,16,26) or len(ids)!=5*n or len(set(names))!=n or len(set(ids))!=len(ids)
                or len(features)!=2 or not split or iq.shape!=(len(ids),2,256)
                or any(len(a)!=len(ids) for f in features for a in f)):
            raise ValueError('Expected paired support records in class order')
        x=project(iq)
        y=np.arange(len(ids))//5
        f=tuple(directions(v) for v in features)
        full=Donors.fit(x,f,y,y>=0)
        six=full if n==6 else Donors.fit(x,(f[1],),y,y<6)
        return cls(names,ids,split,iq,features,full,six)

    @classmethod
    def extend(cls,previous,names,ids,y,split,iq,features):
        """Only newly authorized supports are supplied on each update."""
        previous_n=len(previous.names) if previous is not None else 0
        size=previous_n+len(names)
        if (previous_n,size) not in ((0,6),(6,11),(11,16),(16,26)) or not np.array_equal(
                y,np.repeat(np.arange(previous_n,size),5)) or len(ids)!=len(y):
            raise ValueError('Wrong registration chronology or labels')
        if previous is None:
            return cls.build(names,ids,split,iq,features)
        if split==previous.split:
            raise ValueError('Missing split transition')
        combined=tuple(tuple(np.concatenate((a,b)) for a,b in zip(p,q,strict=True))
                       for p,q in zip(previous.features,features,strict=True))
        return cls.build(previous.names+tuple(names),previous.ids+tuple(ids),split,
                         np.concatenate((previous.iq,iq)),combined)

    def evaluate(self,iq,features,base,control,raw,restored):
        if any(v.shape!=(len(iq),len(self.names)) or not np.isfinite(v).all()
               for v in (base,control,raw,restored)):
            raise ValueError('Inconsistent paired score matrices')
        if any(len(a)!=len(iq) for f in features for a in f):
            raise ValueError('Missing per-record features')
        if len(self.names)==6:
            return {k:control if k=='native_direct' else base for k in ARMS[len(BASE):]}
        x=project(iq)
        w=next(windows(x))
        pair=tuple(directions(v) for v in features)
        direct,pagr=self.full.evidence(x,w,pair)
        anchor=self.initial.evidence(x,w,(pair[1],))[0]
        r,p=normalize(raw),normalize(restored)
        z=normalize(pagr)
        change=z-p
        counterpart=normalize(direct)-r
        return dict(native_direct=adjust(control,counterpart),native_six=adjust(base,normalize(anchor)-p),
                    native_add=adjust(base,z),native_minus=adjust(base,-p),
                    native_half=adjust(base,change,.125),native_double=adjust(base,change,.5),
                    native_raw=adjust(base,counterpart),native_refresh=adjust(base,change))

    def predict_one(self,iq,features,decision):
        if (iq.shape!=(2,256) or self.names!=tuple(decision['classes']) or
                not decision['coordinate_version'].startswith('aligned/S0Q0/'+self.split+'/') or
                not decision['coordinate_version'].endswith('/originals117')):
            raise ValueError('Mismatched registered packet')
        values=self.evaluate(iq[None],features,*(np.asarray(decision[k])[None]
                              for k in ('scores','direct','raw','restored')))
        s=values['native_refresh'][0]
        order=tuple(sorted(range(len(s)),key=lambda i:(-s[i],self.names[i])))
        return dict(classes=self.names,coordinate_version=decision['coordinate_version']+'/native125',
                    scores=s,direct=values['native_direct'][0],winner=self.names[order[0]],
                    candidate_order=order,margin=float(s[order[0]]-s[order[1]]),
                    group_margin=float(s[:6].max()-s[6:].max()) if len(s)>6 else None,
                    incumbent=decision['winner'],rejection_enabled=False)

    def save(self,path):
        data={f'view{i}_{k}':a for i,f in enumerate(self.features) for k,a in zip(BLOCKS,f,strict=True)}
        with path.open('xb') as stream:
            np.savez_compressed(stream,names=self.names,ids=self.ids,sid=self.split,iq=self.iq,**data)

    @classmethod
    def load(cls,path,names,ids,split):
        with np.load(path,allow_pickle=False) as z:
            if str(z['sid'])!=split or tuple(z['names'])!=tuple(names) or tuple(z['ids'])!=tuple(ids):
                raise ValueError('Different enrolled supports or ordering')
            features=tuple(tuple(z[f'view{i}_{k}'] for k in BLOCKS) for i in (0,1))
            return cls.build(names,ids,split,z['iq'],features)
