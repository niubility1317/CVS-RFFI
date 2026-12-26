"""One observation, two deterministic paths and the shift in their shared native features."""
import numpy as np

from .response import Response, episodes, optimize_pair
from .expansion import features
from .preamble import align

VERSION = 'osr-recovery-change-1'
ARMS = ('raw_only','mean','restored_only','joint','change',
        'restored_update','joint_update','change_update')
PRIMARY = ARMS[-1]


def extract(raw,restored,encoder):
    if raw.shape!=restored.shape or raw.ndim!=3 or raw.shape[1:]!=(2,256):
        raise ValueError('Expected matched received and restored packets')
    meta = np.zeros((len(raw),1,320))
    blocks = []
    for i,iq in enumerate((raw,restored)):
        mapped,orbit = encoder(iq,bool(i))
        blocks.append(features(mapped,orbit,iq))
        meta[:,0,i] = align(iq)[1]
    return np.concatenate([*blocks,meta],axis=1).astype(np.float32)


def direction(a):
    # Only native PAMF and signal descriptors share coordinates across the two paths.
    z = a[...,29:42,:].astype(np.float64)-a[...,8:21,:].astype(np.float64)
    return z/np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1e-6)


def measurements(q,x):
    def group(v,b):
        b = b.astype(np.float64,copy=False)
        sim = np.einsum('nvd,ckvd->nckv',v.astype(np.float64,copy=False),b,optimize=True)
        mu = sim.mean(2)
        var = np.maximum(0.,1.-(b.mean(1)**2).sum(2))
        return np.concatenate((mu,sim.max(2),(1.-mu)/(.03+var)),axis=2)
    parts = []
    for i,start in enumerate((0,21)):
        sel = slice(start,start+16)
        a = q[:,-1,i].astype(np.float64)[:,None,None]-x[None,:,:,-1,i]
        gaps = abs(np.angle(np.exp(1j*a)))
        g = np.log(gaps+1e-4)
        parts += [group(q[:,sel],x[:,:,sel]),np.stack([g.min(2),g.mean(2),np.median(g,axis=2)],axis=2)]
    parts.append(group(direction(q),direction(x)))
    return np.concatenate(parts,axis=2),np.median(gaps,axis=2)


def fit(z,y):
    n,c,d = z.shape
    true = y[:,None]==np.arange(c)
    weight = np.where(true,.5,.5/(c-1))/n
    table = np.zeros((5,d+1))
    info = {}
    for j,ix in [(0,np.arange(51)),(2,np.arange(51,102)),(3,np.arange(102)),(4,np.arange(d))]:
        table[j],info[ARMS[j]] = optimize_pair(z,ix,true,weight)
    table[1] = .5*(table[0]+table[2])
    return dict(table=table),info


def source_fit(x,rx,day,y):
    z,target,_ = episodes(x,rx,day,y,measure=measurements)
    return fit(z,target)


def logits(q,x,params):
    z,gaps = measurements(q,x)
    table = params['table']
    return np.moveaxis(z@table[:,:-1].T+table[:,-1],-1,0),gaps


class Fusion(Response):
    version,arms,depth,width = VERSION,ARMS,43,142
    predict = staticmethod(logits)
