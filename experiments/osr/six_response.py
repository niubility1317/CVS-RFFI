"""Six calibrated partial similarities sharing one frozen forward per path and orbit."""
import numpy as np

from . import branch_correlation as branch,partial_identity as partial,band_span as band
from . import local_activation as patch,phase_anchor as anchor

VERSION='osr-six-response-1'
SPACE=branch.SPACE+'-band-patch-anchor-v1'
WIDTH=patch.CHANNELS*64
DEPTH=band.DEPTH+(patch.DEPTH-branch.DEPTH)+(anchor.DEPTH-branch.DEPTH)
ARMS=(*partial.ARMS[:5],'partial_linked','six_free','six_linked')
PRIMARY='six_linked'


def reduce_views(v):
    import torch
    h=anchor.reduce_views(v)
    return torch.cat((h,v[:,:,branch.WIDTH:].mean(0)),dim=1)


def encode(reader,iq,device,batch):
    return branch.encode(reader,iq,device,batch,descriptor=patch.combined,
                         width=branch.WIDTH+3*WIDTH,reducer=reduce_views)


def extract(raw,restored,encoder,*,aligned=False):
    spatial=[]
    phase=[]
    def split(iq,recovered):
        mapped,native,values=encoder(iq,recovered)
        a=values[:,branch.WIDTH:]
        # Recovered and already-compensated raw both use the unshifted grid.
        phase.append(anchor.anchored(iq,a[:,:2*WIDTH],recovered or aligned))
        grid=a[:,2*WIDTH:].reshape(len(iq),patch.CHANNELS,64)
        spatial.append(patch.patches(grid,recovered or aligned).reshape(len(iq),patch.WIDTH))
        return mapped,native,values[:,:branch.WIDTH]
    core=band.extract(raw,restored,split)
    def pack(bank,module):
        pad=(module.DEPTH-branch.DEPTH)*320-2*module.WIDTH
        return np.pad(np.column_stack(bank),((0,0),(0,pad))).reshape(len(raw),-1,320)
    return np.concatenate((core,pack(spatial,patch),pack(phase,anchor)),axis=1).astype('f',copy=False)


def blocks(x):
    if x.ndim!=3 or x.shape[1:]!=(DEPTH,320):
        raise ValueError('Wrong six-response feature space')
    cut=band.DEPTH+patch.DEPTH-branch.DEPTH
    yield x[:,:band.DEPTH]
    for block in (x[:,band.DEPTH:cut],x[:,cut:]):
        yield np.concatenate((x[:,:branch.DEPTH],block),axis=1)


def grams(q,bank):
    pairs=[]
    for module,a,b in zip((partial,patch,anchor),blocks(q),blocks(bank),strict=True):
        pairs.append(module.grams(a,a if q is bank else b))
    return tuple(np.concatenate(values) for values in zip(*pairs,strict=True))


def peaks(z):
    if z.ndim!=3 or z.shape[1]!=6 or not np.isfinite(z).all():
        raise ValueError('Need six matched response fields')
    reference=z[:,:2].mean(1).max(1)
    return np.column_stack((reference,z.max(2).mean(1),z.mean(1).max(1)))


def adjust(control,z,rule):
    return partial.adjust(control,z,rule,summary=peaks)


class Six(partial.Partial):
    version,depth=VERSION,DEPTH
    kernel=staticmethod(grams)
    summary=staticmethod(peaks)


class Membership(partial.Membership):
    version,space,depth,arms,primary,backend=VERSION,SPACE,DEPTH,ARMS,PRIMARY,Six

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
