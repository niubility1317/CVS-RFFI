"""Within-record temporal relations in fixed PAMF time and amplifier activations."""
import numpy as np

from . import branch_correlation as branch,field_projector as field

VERSION='osr-temporal-gram-1'
SPACE=branch.SPACE+'-temporal-cka64'
WINDOW=64
WIDTH=WINDOW*(WINDOW+1)//2
DEPTH=branch.DEPTH+4*WIDTH//320
ARMS=(*field.ARMS[:5],'time_gram','pa_gram','temporal_both')
PRIMARY='temporal_both'


def temporal(x):
    """Symmetric vectorization of the time-centered linear Gram with unit Frobenius norm."""
    import torch
    if x.ndim!=3 or x.shape[2]!=WINDOW:
        raise ValueError('Wrong time grid')
    x=x.float()
    x=x-x.mean(2,keepdim=True)
    g=torch.bmm(x.transpose(1,2),x)
    g=g/torch.linalg.vector_norm(g,dim=(1,2),keepdim=True).clamp_min(1e-12)
    i,j=torch.triu_indices(WINDOW,WINDOW,offset=1,device=x.device)
    return torch.cat((g.diagonal(dim1=1,dim2=2),g[:,i,j]*(2.**.5)),dim=1)


def combined(time,pa):
    import torch
    return torch.cat((branch.correlations(time,pa),temporal(time),temporal(pa)),dim=1)


def encode(reader,iq,device,batch):
    return branch.encode(reader,iq,device,batch,descriptor=combined,width=branch.WIDTH+2*WIDTH)


def extract(raw,restored,encoder):
    extras=[]
    def split(iq,recovered):
        mapped,native,extra=encoder(iq,recovered)
        extras.append(extra[:,branch.WIDTH:])
        return mapped,native,extra[:,:branch.WIDTH]
    core=branch.extract(raw,restored,split)
    tail=np.column_stack(extras).reshape(len(raw),DEPTH-branch.DEPTH,320)
    return np.concatenate((core,tail),axis=1).astype('f',copy=False)


def grams(q,bank):
    def vectors(x):
        if x.ndim!=3 or x.shape[1:]!=(DEPTH,320):
            raise ValueError('Wrong temporal feature space')
        g=x[:,branch.DEPTH:].reshape(len(x),2,2,WIDTH).astype(float)
        # Normalize each branch/path after averaging the eight rotated views.
        g/=np.maximum(np.linalg.norm(g,axis=3,keepdims=True),1.e-12)
        return g.transpose(2,0,1,3).reshape(2,len(x),-1)/np.sqrt(2.)
    a=vectors(q)
    b=a if q is bank else vectors(bank)
    k=a@b.transpose(0,2,1)
    d=(a*a).sum(2)
    return tuple(np.stack((v[0],v[1],v.mean(0))) for v in (k,d))


class Temporal(field.Fields):
    version,depth=VERSION,DEPTH
    kernel=staticmethod(grams)


class Membership(field.Membership):
    version,space,depth,arms,primary,backend=VERSION,SPACE,DEPTH,ARMS,PRIMARY,Temporal

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
