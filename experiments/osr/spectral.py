"""Repeated L-STF spectra and fourth-order carrier products for classifier-free matching."""
from pathlib import Path

import numpy as np

from . import fusion,transition
from .portable import Membership as BaseMembership
from .preamble import align
from .response import episodes,optimize_pair

SPACE = 'pamf-f0-2701-orbit-cca-r69-stf-v1'
VERSION = 'osr-stf-quartet-1'
ARMS = ('joint','event_odds','occupied','occupied_event','guard','guard_event','quartet','quartet_event')
PRIMARY = ARMS[-1]
DEPTH = 55
ACTIVE = np.r_[-6:0,1:7]
EDGE = np.r_[-9:-6,7:10]
PRODUCTS = tuple(np.array([(a,b,c,a+b-c) for a in ACTIVE for b in ACTIVE for c in ACTIVE
                           if a<=b and a+b-c in side]).T for side in np.split(EDGE,2))


def descriptors(periods):
    """Periods are corrected for the common CFO before this transform."""
    spectrum = np.fft.fft(periods,axis=-1)/20.
    center = spectrum.mean(1)
    power = abs(center)**2
    noise = (abs(spectrum-center[:,None])**2).mean(1)/7.
    ref = np.maximum(power[:,ACTIVE].mean(1,keepdims=True),1e-12)
    floor = 1e-5*ref
    u = center/np.sqrt(power+noise+floor)
    def complex_block(z):
        return np.column_stack((z.real,z.imag))
    def level(ix):
        return np.log((power[:,ix]+floor)/ref)
    i = np.r_[-5:-1,2:6]
    curvature = u[:,i-1]*u[:,i+1]*u[:,i].conj()**2
    blocks = [level(ACTIVE),complex_block(curvature),level(EDGE),
              (power[:,EDGE]-noise[:,EDGE])/(power[:,EDGE]+noise[:,EDGE]+floor)]
    for a,b,c,g in PRODUCTS:
        blocks.append(complex_block(u[:,a]*u[:,b]*u[:,c].conj()*u[:,g].conj()))
    return np.stack([np.pad(v,((0,0),(0,320-v.shape[1]))) for v in blocks],axis=1)


def extract(raw,restored,encoder):
    normal = fusion.extract(raw,restored,encoder)
    extra = [descriptors(align(iq)[0][:,20:180].reshape(-1,8,20)) for iq in (raw,restored)]
    return np.concatenate([normal,*extra],axis=1).astype(np.float32)


def measurements(q,x):
    plain,gaps = fusion.measurements(q[:,:43],x[:,:,:43])
    # Order blocks by experiment: both paths' occupied, then edge, then phase products.
    idx = np.arange(43,55).reshape(2,3,2).transpose(1,0,2).ravel()
    a,b = q[:,idx].astype(float),x[:,:,idx].astype(float)
    dot = np.einsum('nvd,ckvd->nckv',a,b,optimize=True)
    aa = (a*a).sum(-1)[:,None,None,:]
    bb = (b*b).sum(-1)[None]
    dist = np.maximum(aa+bb-2*dot,0.)
    sim = dot/np.sqrt(np.maximum(aa*bb,1e-12))
    new = np.stack((dist.mean(2),dist.min(2),sim.mean(2)),axis=-1)
    return np.concatenate([plain[:,:,:102],new.reshape(len(q),len(x),36)],axis=-1),gaps


def source_fit(x,rx,day,y,table):
    z,target,_ = episodes(x,rx,day,y,measure=measurements)
    true = target[:,None]==np.arange(6)
    weight = np.where(true,.5,.1)/len(target)
    result = np.zeros((4,139))
    result[0,:102],result[0,-1] = table[3,:102],table[3,-1]
    info = {}
    for j in range(1,4):
        result[j],info[ARMS[j*2]] = optimize_pair(z,np.arange(102+12*j),true,weight)
    return dict(table=result),info


def heads(q,x,params):
    z,_ = measurements(q,x)
    w = params['table']
    scores = z@w[:,:-1].T+w[:,-1]
    if not np.isfinite(scores).all():
        raise ValueError('Unusable spectral measurements')
    return np.moveaxis(scores,-1,0)


class Spectral:
    def __init__(self,x,counts,cuts,audit,params):
        self.x,self.counts,self.cuts,self.audit,self.params = x,counts,cuts,audit,params

    @classmethod
    def register(cls,batch,previous=None,params=None):
        if batch.ndim!=4 or batch.shape[1:]!=(5,DEPTH,320) or len(batch)<2:
            raise ValueError('Expected at least two identities and five observations each')
        if previous is None:
            if params is None or params['table'].shape!=(4,139):
                raise ValueError('Wrong spectral comparator')
            x,counts,cuts,audit = batch.copy(),[],np.empty((0,4,11)),[]
        else:
            if params is not None:
                raise ValueError('Cannot replace frozen measurements during registration')
            x = np.concatenate((previous.x,batch))
            counts,cuts,audit,params = previous.counts,previous.cuts,list(previous.audit),previous.params
        held = np.concatenate([heads(x[:,i],np.delete(x,i,axis=1),params) for i in range(5)],axis=1)
        rows,diag = zip(*(transition.calibrate(h,counts,cuts[:,j]) for j,h in enumerate(held)))
        return cls(x,counts+[len(x)],np.concatenate((cuts,np.array(rows)[None])),np.stack(audit+[diag]),params)

    def scores(self,q):
        h = heads(q,self.x,self.params)
        s = [transition.replay(a,self.counts,self.cuts[:,j])[:,[0,7]] for j,a in enumerate(h)]
        return np.column_stack(s),np.column_stack(h)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            if str(f['version'])!=VERSION or f['support'].shape!=(f['counts'][-1],5,DEPTH,320):
                raise ValueError('Wrong spectral state')
            return cls(f['support'],f['counts'].tolist(),f['cuts'],f['audit'],dict(table=f['table']))


class Membership(BaseMembership):
    space,version,depth,arms,primary,backend = SPACE,VERSION,DEPTH,ARMS,PRIMARY,Spectral

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
