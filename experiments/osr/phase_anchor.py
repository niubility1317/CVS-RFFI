"""Reference a local first phase harmonic to the matching four IQ samples."""
import numpy as np

from . import branch_correlation as branch,local_activation as patch
from .local_activation import CHANNELS,adjust

VERSION='osr-phase-anchor-1'
SPACE=branch.SPACE+'-local-h1-ref4'
WIDTH=2*patch.WIDTH
DEPTH=branch.DEPTH+(2*WIDTH+319)//320
ARMS=(*patch.ARMS[:5],'anchor_magnitude','anchor_complex','anchor_linked')
PRIMARY='anchor_linked'


def reduce_views(v):
    """Preserve the original mean for all earlier channel-based controls."""
    import torch
    if v.ndim!=3 or v.shape[0]!=8:
        raise ValueError('Need C8 hidden activations')
    base=v[:,:,:branch.WIDTH].mean(0)
    h=v[:,:,branch.WIDTH:]
    # Opposite rotations cancel the phase-invariant component before reduction.
    d=h[:4]-h[4:]
    re=(d[0]+(d[1]-d[3])*(.5**.5))/8.
    im=(-d[2]-(d[1]+d[3])*(.5**.5))/8.
    return torch.cat((base,re,im),dim=1)


def encode(reader,iq,device,batch):
    return branch.encode(reader,iq,device,batch,descriptor=patch.combined,
                         width=branch.WIDTH+2*CHANNELS*64,reducer=reduce_views)


def anchored(iq,values,recovered):
    """Demodulate before folding seven periods to allow phase shifts along the packet."""
    if iq.shape!=(len(values),2,256) or not np.isfinite(iq).all():
        raise ValueError('Invalid IQ for phase reference')
    samples=(iq[:,0].astype(float)+1j*iq[:,1]).reshape(len(iq),64,4)
    ref=samples.sum(2)/np.maximum(2.*np.linalg.norm(samples,axis=2),1.e-12)
    z=values.reshape(len(iq),2,CHANNELS,64)
    field=(z[:,0]+1j*z[:,1])*ref.conj()[:,None,:]
    folded=patch.patches(field,recovered)
    return np.stack((folded.real,folded.imag),axis=1).reshape(len(iq),WIDTH)


def extract(raw,restored,encoder):
    extra=[]
    def split(iq,recovered):
        mapped,native,values=encoder(iq,recovered)
        extra.append(anchored(iq,values[:,branch.WIDTH:],recovered))
        return mapped,native,values[:,:branch.WIDTH]
    core=branch.extract(raw,restored,split)
    pad=(DEPTH-branch.DEPTH)*320-2*WIDTH
    tail=np.pad(np.column_stack(extra),((0,0),(0,pad)))
    return np.concatenate((core,tail.reshape(len(raw),-1,320)),axis=1).astype('f',copy=False)


def vectors(x):
    if x.ndim!=3 or x.shape[1:]!=(DEPTH,320):
        raise ValueError('Wrong phase anchor space')
    flat=x[:,branch.DEPTH:].reshape(len(x),-1)[:,:2*WIDTH]
    views=flat.reshape(len(x),2,2,CHANNELS,17)
    blocks=[]
    for part in (views[:,:,:,:branch.T],views[:,:,:,branch.T:]):
        for segment in (part[...,:5],part[...,5:]):
            z=segment.reshape(len(x),2,2,-1).astype(float)
            blocks.append(z/np.maximum(np.linalg.norm(z,axis=(2,3),keepdims=True),1.e-10))
    x=np.concatenate(blocks,axis=3).transpose(0,2,1,3).reshape(len(x),2,-1)/np.sqrt(8.)
    return np.linalg.norm(x,axis=1),x.reshape(len(x),-1)


def grams(q,bank):
    u=vectors(q)
    v=u if q is bank else vectors(bank)
    pairs=[(a@b.T,(a*a).sum(1)) for a,b in zip(u,v,strict=True)]
    return tuple(np.stack(v) for v in zip(*pairs,strict=True))


class Anchor(patch.Patch):
    version,depth=VERSION,DEPTH
    kernel=staticmethod(grams)


class Membership(patch.Membership):
    version,space,depth,arms,primary,backend=VERSION,SPACE,DEPTH,ARMS,PRIMARY,Anchor

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
