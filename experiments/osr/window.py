"""Contrast equal-length L-STF windows against a common within-packet reference."""
from pathlib import Path

import numpy as np

from . import admission,spectral,transition
from .portable import Membership as BaseMembership
from .response import episodes,optimize_pair

SPACE = 'pamf-f0-2701-orbit-cca-r69-stf-window-v1'
VERSION = 'osr-window-1'
ARMS = ('quartet','peak_event','middle','middle_event','last','last_event','first','first_event')
PRIMARY = 'first_event'
DEPTH = 79
PROBES = (5,9,0)
REF = (2,3,4,6,7,8)


def window(iq):
    if iq.ndim!=3 or iq.shape[1:]!=(2,256) or not np.isfinite(iq).all():
        raise ValueError('Expected a finite received packet')
    z = iq[:,0,:200].astype(float)+1j*iq[:,1,:200]
    periods = z.reshape(-1,10,20)
    lo = [2,3,6,7]
    phase = np.angle((periods[:,[3,4,7,8]]*periods[:,lo].conj()).sum((1,2)))
    aligned = (z*np.exp(-1j*phase[:,None]*np.arange(200)/20)).reshape(-1,10,20)
    ref = aligned[:,REF].mean(1)
    scale = np.sqrt((abs(aligned[:,REF])**2).mean((1,2),keepdims=True))
    if (scale<1e-9).any():
        raise ValueError('Missing periodic reference')
    ref = ref/scale[:,0]
    template = np.fft.fft(ref)/20
    blocks = []
    def pack(c):
        return np.column_stack((c.real,c.imag))
    for i in PROBES:
        part = aligned[:,i]/scale[:,0]
        diff = part-ref
        # Retain both the magnitude and the complex departure from the common template.
        curve = abs(part)-abs(ref)
        local = pack(diff*ref.conj())
        delta = np.fft.fft(diff)/20
        relative = delta*template.conj()/(abs(template)**2+.01*(abs(template)**2).mean(1,keepdims=True)+1e-12)
        spectral_delta = pack(relative[:,spectral.ACTIVE])
        energy = np.log1p(abs(diff)**2)
        blocks.extend((curve,local,spectral_delta,energy))
    return np.stack([np.pad(b,((0,0),(0,320-b.shape[1]))) for b in blocks],axis=1)


def extract(raw,restored,encoder):
    plain = spectral.extract(raw,restored,encoder)
    extra = np.stack((window(raw),window(restored)),axis=1)
    # [middle, last, first] x [raw, restored] x four equal-budget blocks.
    extra = extra.reshape(len(raw),2,3,4,320).transpose(0,2,1,3,4).reshape(len(raw),24,320)
    return np.concatenate((plain,extra),axis=1).astype(np.float32)


def measurements(q,x):
    plain,gaps = spectral.measurements(q[:,:55],x[:,:,:55])
    a,b = q[:,55:].astype(float),x[:,:,55:].astype(float)
    dot = np.einsum('nvd,ckvd->nckv',a,b,optimize=True)
    aa = (a*a).sum(-1)[:,None,None,:]
    bb = (b*b).sum(-1)[None]
    dist = np.maximum(aa+bb-2*dot,0.)
    sim = dot/np.sqrt(np.maximum(aa*bb,1e-12))
    new = np.stack((dist.mean(2),dist.min(2),sim.mean(2)),axis=-1)
    return np.concatenate([plain,new.reshape(len(q),len(x),72)],axis=-1),gaps


def source_fit(x,rx,day,y,table):
    if table.shape!=(4,139):
        raise ValueError('Expected the frozen r22 bank')
    z,target,_ = episodes(x,rx,day,y,measure=measurements)
    true = target[:,None]==np.arange(6)
    weight = np.where(true,.5,.1)/len(target)
    result = np.zeros((4,211))
    result[0,:138],result[0,-1] = table[3,:138],table[3,-1]
    info = {}
    for j in range(1,4):
        ix = np.r_[0:138,138+24*(j-1):138+24*j]
        result[j],info[ARMS[j*2]] = optimize_pair(z,ix,true,weight)
    return dict(table=result),info


def heads(q,x,params):
    z,_ = measurements(q,x)
    w = params['table']
    scores = z@w[:,:-1].T+w[:,-1]
    if not np.isfinite(scores).all():
        raise ValueError('Invalid window comparison')
    return np.moveaxis(scores,-1,0)


class Windows(spectral.Spectral):
    depth,width,version = DEPTH,211,VERSION
    predict = staticmethod(heads)

    @classmethod
    def prepare(cls,held,params,counts):
        return held,params

    @classmethod
    def register(cls,batch,previous=None,params=None):
        if batch.ndim!=4 or batch.shape[1:]!=(5,cls.depth,320) or len(batch)<2:
            raise ValueError('Need five complete packets per registered identity')
        if previous is None:
            if params is None or params['table'].shape!=(4,cls.width):
                raise ValueError('Wrong comparison table')
            x,counts,cuts,audit = batch.copy(),[],np.empty((0,4,3,11)),[]
        else:
            if params is not None or not isinstance(previous,cls):
                raise ValueError('Mismatched enrollment or source')
            x = np.concatenate((previous.x,batch))
            counts,cuts,audit,params = previous.counts,previous.cuts,list(previous.audit),previous.params
        held = np.concatenate([cls.predict(x[:,i],np.delete(x,i,axis=1),params) for i in range(5)],axis=1)
        held,params = cls.prepare(held,params,counts)
        rows,diag = [],[]
        for j,h in enumerate(held):
            prev = cuts[:,j]
            # Only the individual-winner rule uses this row; the other-view scores are unused.
            global_row = np.zeros(11)
            global_row[0] = np.quantile(transition.pool(h),.05)
            entry,check = admission.fit_entry(h,h,counts,prev,global_row[0])
            rows.append(np.stack((global_row,global_row,entry)))
            diag.append(check[1])
        return cls(x,counts+[len(x)],np.concatenate((cuts,np.array(rows)[None])),np.stack(audit+[diag]),params)

    def scores(self,q):
        return self.apply_scores(self.predict(q,self.x,self.params))

    def apply_scores(self,h):
        result = []
        for i,z in enumerate(h):
            result.extend((transition.pool(z)-self.cuts[-1,i,1,0],
                           admission.history(z,z,self.counts,self.cuts[:,i])[:,1]))
        return np.column_stack(result),np.column_stack(h)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            if str(f['version'])!=cls.version or f['support'].shape!=(f['counts'][-1],5,cls.depth,320):
                raise ValueError('Wrong window state')
            return cls(f['support'],f['counts'].tolist(),f['cuts'],f['audit'],dict(table=f['table']))


class Membership(BaseMembership):
    space,version,depth,arms,primary,backend = SPACE,VERSION,DEPTH,ARMS,PRIMARY,Windows

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
