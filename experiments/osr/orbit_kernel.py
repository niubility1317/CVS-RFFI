"""Phase-orbit power and bispectral kernels for independent WiSig membership."""
from functools import cached_property

import numpy as np

from experiments.pamf_phase2_practical import phase_orbit
from . import relative, spectral, registration_wccn as w
from .portable import Membership as BaseMembership

SPACE = 'pamf-f0-2701-r69-wisig-orbit-kernel-v1'
VERSION = 'osr-wisig-orbit-kernel-1'
ARMS = ('quartet','peak_event','center','center_event',
        'power','power_event','coupling','coupling_event')
PRIMARY = 'coupling_event'
# Seven normalized blocks, except the phase-constant FFT. Two paths and two harmonics.
WIDTH = 4*160+3*112
PAYLOAD = 2*2*2*WIDTH
DEPTH = spectral.DEPTH+(PAYLOAD+319)//320


def harmonic(views):
    """First and second Fourier modes over eight rotations of the very same observation."""
    if views.ndim!=3 or views.shape[0]!=8 or not np.isfinite(views).all():
        raise ValueError('Need eight finite phase views')
    f = np.fft.rfft(views,axis=0)[1:3].transpose(1,0,2)
    norms = np.linalg.norm(f,axis=2,keepdims=True)
    z = np.divide(f,norms,out=np.zeros_like(f),where=norms>1e-6)
    return np.stack((z.real,z.imag),axis=2).astype('f')


def aggregate(phases):
    ordinary = phase_orbit.ensemble_moments(phases)
    views = np.stack([np.column_stack([b for i,b in enumerate(phase_orbit.blocks(p)) if i!=1])
                      for p in phases])
    ordinary['harmonics'] = harmonic(views)
    return ordinary


def encode(reader, iq, device, batch):
    f, logits = phase_orbit.extract(reader, iq, device, None, batch, aggregate=aggregate,
                                    return_phase_logits=True,phase_eighths=True,fast_transfer=True)
    extra = f.pop('harmonics')
    return dict(f,teacher_phase_logits=logits),extra


def extract(raw, restored, encoder):
    extra = []
    def collect(iq, recovered):
        mapped, native, z = encoder(iq, recovered)
        if z.shape != (len(iq),2,2,WIDTH):
            raise ValueError('Unexpected phase-orbit feature shape')
        extra.append(z.reshape(len(iq),-1))
        return mapped,native
    base = spectral.extract(raw,restored,collect)
    packed = np.pad(np.column_stack(extra),((0,0),(0,(DEPTH-spectral.DEPTH)*320-PAYLOAD)))
    return np.concatenate((base,packed.reshape(len(raw),-1,320)),axis=1).astype('f')


def modes(x):
    a = x[...,spectral.DEPTH:,:].reshape(*x.shape[:-2],-1)[...,:PAYLOAD]
    a = a.reshape(*x.shape[:-2],2,2,2,WIDTH).astype(float)
    return a[...,0,:] + 1j*a[...,1,:]


def kernels(q, bank):
    """Inner products in invariant tensor feature spaces, without materializing tensors."""
    flat = bank.reshape(-1,*bank.shape[2:])
    values = []
    for path in (0,1):
        a,b = [q[:,path,m].conj()@flat[:,path,m].T for m in (0,1)]
        values.append(np.stack((.5*(abs(a)**2+abs(b)**2),(a*a*b.conj()).real)))
    return np.mean(values,axis=0).reshape(2,len(q),*bank.shape[:2]).mean(-1)


class Proposals:
    def __init__(self,bank,params):
        self.base = w.Comparison(bank[:,:,:spectral.DEPTH],params['table'])
        self.bank = modes(bank)
        references = self.bank[:relative.PANEL].reshape(-1,2,2,WIDTH)
        scores = kernels(references,self.bank)
        self.null = []
        labels = np.repeat(np.arange(relative.PANEL),bank.shape[1])
        for j in range(len(bank)):
            self.null.append(scores[:,labels!=j,j])

    def confirm(self,z):
        k = kernels(z,self.bank)
        values = []
        for j,ref in enumerate(self.null):
            d = k[:,:,j,None]-ref[:,None,:]
            # Unit vectors, up to three complex inner-product factors. Treat variation
            # at the FP64 contraction error scale as a tie across GEMV/GEMM calls.
            tol = 16*WIDTH*np.finfo(float).eps
            wins = (d>tol).sum(-1)+.5*(abs(d)<=tol).sum(-1)
            values.append(np.log(2*(wins+.5)/(ref.shape[1]+1)))
        return np.stack(values,axis=-1)

    def __call__(self, q):
        h, base = self.base(q[:,:spectral.DEPTH])
        power, coupling = self.confirm(modes(q))
        return np.stack((h,base,base+power,base+coupling))


class OrbitGate(w.Registration):
    version, depth = VERSION, DEPTH

    @classmethod
    def register(cls,batch,previous=None,params=None):
        if batch.ndim!=4 or batch.shape[1:]!=(5,DEPTH,320) or not len(batch):
            raise ValueError('Need five harmonic observations per device')
        if previous is None:
            if len(batch)!=6 or params is None or params['table'].shape!=(4,139):
                raise ValueError('Missing r47 coefficients or initial reference panel')
            x,counts=batch.copy(),[6]
        else:
            if params is not None or not isinstance(previous,cls):
                raise ValueError('Cannot replace the registered matcher')
            x,counts,params=np.concatenate((previous.x,batch)),previous.counts+[len(previous.x)+len(batch)],previous.params
        held = np.stack([Proposals(np.delete(x,i,axis=1),params)(x[:,i]) for i in range(5)],axis=1)
        if not np.isfinite(held).all():
            raise ValueError('Invalid harmonic comparison')
        cuts,audit=w.refit(held,counts)
        return cls(x,counts,cuts,audit,params)

    @cached_property
    def prepared(self):
        return Proposals(self.x,self.params)

    def scores(self,q):
        return self.apply_scores(self.prepared(q))


class Membership(BaseMembership):
    space,version,depth,arms,primary,backend = SPACE,VERSION,DEPTH,ARMS,PRIMARY,OrbitGate

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
