"""Retain both channel identity and packet position in phase-averaged PAMF activations."""
import numpy as np

from . import branch_correlation as branch,partial_identity as partial

VERSION='osr-local-activation-1'
SPACE=branch.SPACE+'-ordered5x12'
CHANNELS=branch.T+branch.P
WIDTH=CHANNELS*17
DEPTH=branch.DEPTH+(2*WIDTH+319)//320
ARMS=(*partial.ARMS[:5],'repeat_patch','tail_patch','patch_linked')
PRIMARY='patch_linked'


def combined(time,pa):
    import torch
    return torch.cat((branch.correlations(time,pa),time.flatten(1),pa.flatten(1)),1)


def encode(reader,iq,device,batch):
    return branch.encode(reader,iq,device,batch,descriptor=combined,width=branch.WIDTH+CHANNELS*64)


def patches(x,recovered):
    """The raw channel path has a 24-sample delay, i.e. six feature cells."""
    if x.shape[1:]!=(CHANNELS,64) or not np.isfinite(x).all():
        raise ValueError('Invalid PAMF activation grid')
    start=10 if recovered else 16
    repeat=x[:,:,start:start+35].reshape(len(x),CHANNELS,7,5).mean(2)
    tail=x[:,:,start+35:start+47]
    return np.concatenate((repeat-repeat.mean(2,keepdims=True),tail-tail.mean(2,keepdims=True)),2)


def extract(raw,restored,encoder):
    extra=[]
    def split(iq,recovered):
        mapped,native,values=encoder(iq,recovered)
        grid=values[:,branch.WIDTH:].reshape(len(iq),CHANNELS,64)
        extra.append(patches(grid,recovered).reshape(len(iq),WIDTH))
        return mapped,native,values[:,:branch.WIDTH]
    core=branch.extract(raw,restored,split)
    pad=(DEPTH-branch.DEPTH)*320-2*WIDTH
    tail=np.pad(np.column_stack(extra),((0,0),(0,pad)))
    return np.concatenate((core,tail.reshape(len(raw),-1,320)),axis=1).astype('f',copy=False)


def vectors(x,lo,hi):
    if x.ndim!=3 or x.shape[1:]!=(DEPTH,320):
        raise ValueError('Wrong patch feature space')
    flat=x[:,branch.DEPTH:].reshape(len(x),-1)[:,:2*WIDTH]
    views=flat.reshape(len(x),2,CHANNELS,17)[:,:,:,lo:hi]
    blocks=[]
    for part in (views[:,:,:branch.T],views[:,:,branch.T:]):
        z=part.reshape(len(x),2,-1).astype(float)
        blocks.append(z/np.maximum(np.linalg.norm(z,axis=2,keepdims=True),1.e-12))
    return np.concatenate(blocks,axis=2).reshape(len(x),-1)/2.


def grams(q,bank):
    out=[]
    for lo,hi in ((0,5),(5,17)):
        a=vectors(q,lo,hi)
        b=a if q is bank else vectors(bank,lo,hi)
        out.append((a@b.T,(a*a).sum(1)))
    return tuple(np.stack(v) for v in zip(*out,strict=True))


def peaks(z):
    if z.ndim!=3 or z.shape[1]!=2 or not np.isfinite(z).all():
        raise ValueError('Invalid partial patch evidence')
    return np.column_stack((z.max(2),z.mean(1).max(1)))


def adjust(control,z,rule):
    return partial.adjust(control,z,rule,summary=peaks)


class Patch(partial.Partial):
    version,depth=VERSION,DEPTH
    kernel=staticmethod(grams)
    summary=staticmethod(peaks)


class Membership(partial.Membership):
    version,space,depth,arms,primary,backend=VERSION,SPACE,DEPTH,ARMS,PRIMARY,Patch

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
