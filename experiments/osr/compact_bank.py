"""Centroid-only WiSig membership, independent of any identity classifier or dataset API."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

VERSION = 'osr-wisig-centroids-1'
SPACE = 'pamf-f0-c8-r69-native-wisig-v1'
KEYS = ('z_id', 'fft', 't_emb', 'f_emb', 'pa_local', 'sig0', 'sig1', 'sig2')
WIDTHS = (320, 192, 320, 320, 320, 224, 224, 224)
WIDTH = 2*sum(WIDTHS)
SPLIT = np.cumsum(WIDTHS*2)[:-1]


def unit(x):
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(length).all() or (length < 1e-12).any():
        raise ValueError('Empty or nonfinite feature')
    return x/length


def pack(raw, restored):
    """C8 mean/std features from the frozen PAMF, not logits or transmitter labels."""
    parts = []
    for bank in (raw, restored):
        blocks = [bank[k] for k in KEYS[:5]]+list(np.split(bank['sig_views'],3,axis=1))
        if any(z.ndim!=2 or z.shape[1]!=w for z,w in zip(blocks,WIDTHS)):
            raise ValueError('Wrong native feature layout')
        parts.extend(unit(np.asarray(z,float)) for z in blocks)
    return np.column_stack(parts).astype('f')


def project(features, origin):
    z = np.asarray(features,float)-origin
    return np.concatenate([unit(part) for part in np.split(z,SPLIT,axis=-1)],axis=-1)/4.


def bounds(centers, radius):
    gram = centers.astype(float)@centers.astype(float).T
    separation = np.maximum(0.,np.diag(gram)[:,None]+np.diag(gram)-2*gram)
    np.fill_diagonal(separation,np.inf)
    # Strictly exclude each other registered center; no claim of disjoint balls.
    nearest = np.nextafter(separation.min(axis=1),0.)
    return np.minimum(radius,nearest)


@dataclass(frozen=True)
class Bank:
    names: tuple
    origin: np.ndarray
    centers: np.ndarray
    radius: np.ndarray
    mode: str

    def save(self,path):
        with Path(path).open('xb') as f:
            np.savez(f,version=VERSION,space=SPACE,**vars(self))

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            if str(f['version'])!=VERSION or str(f['space'])!=SPACE:
                raise ValueError('Wrong bank version')
            names=tuple(f['names'].tolist())
            if f['centers'].shape!=(len(names),WIDTH) or f['origin'].shape!=(WIDTH,) or f['radius'].shape!=(len(names),):
                raise ValueError('Wrong centroid dimensions')
            return cls(names,f['origin'],f['centers'],f['radius'],str(f['mode']))

    def scores(self,x):
        if x.ndim!=2 or x.shape[1]!=WIDTH:
            raise ValueError('Expected one row per WiSig packet')
        v = project(x,self.origin)
        c = self.centers.astype(float)
        d = np.maximum(0.,(v*v).sum(1)[:,None]+(c*c).sum(1)-2*(v@c.T))
        static = self.radius-d
        dynamic = bounds(c,self.radius)-d
        return np.column_stack((static.max(1),dynamic.max(1))), dynamic

    def verify_one(self,feature,*,space):
        if space!=SPACE or np.shape(feature)!=(WIDTH,):
            raise ValueError('Wrong packet representation')
        score,h = self.scores(np.asarray(feature)[None])
        margin = float(score[0,1])
        return dict(version=VERSION, accepted=margin>=0, margin=margin,
                    match=self.names[int(h[0].argmax())] if margin>=0 else None)


def register(names, features, *, space, previous=None, origin=None):
    """Use exactly the current five-shot batch. No older packet vector is needed."""
    names=tuple(names)
    if (space!=SPACE or not names or features.shape!=(len(names),5,WIDTH)
            or len(set(names))!=len(names) or not all(isinstance(k,str) for k in names)):
        raise ValueError('Need five native observations per new transmitter')
    if previous is not None:
        if origin is not None or set(previous.names)&set(names):
            raise ValueError('Cannot change origin or enroll a device twice')
        origin,mode = previous.origin,previous.mode
    elif origin is None:
        if len(names)<2:
            raise ValueError('Need multiple initial devices for a target mean')
        origin,mode = features.mean((0,1),dtype=float).astype('f'),'target'
    else:
        origin,mode = np.array(origin,dtype='f',copy=True),'aggregate'
    if origin.shape!=(WIDTH,) or not np.isfinite(origin).all():
        raise ValueError('Invalid mean')
    z=project(features,origin)
    total=z.sum(1)
    centers=unit(total).astype('f')
    # Largest five-way leave-one-out squared chord distance, one scalar per TX.
    radius=((z-unit(total[:,None]-z))**2).sum(-1).max(1)
    if previous is not None:
        names=previous.names+names
        centers=np.vstack((previous.centers,centers))
        radius=np.r_[previous.radius,radius]
    if len(names)<2 or np.any(bounds(centers,radius)<=0):
        raise ValueError('Coincident or unsupported device centers')
    return Bank(names,origin,centers,radius,mode)
