"""Learn nonnegative fusion weights from off-diagonal, pair-centered support kernels."""
import numpy as np
from scipy.optimize import nnls

from . import six_response as six,partial_identity as partial,band_span as band
from .six_response import DEPTH,SPACE,encode,extract
from .growth_sign import replay_inputs
from .cohort_offset import Offset

VERSION='osr-support-alignment-1'
ARMS=(*six.ARMS[:5],'six_linked','align_direct','align_joint')
PRIMARY='align_joint'


def pair_vectors(K):
    """Remove row/column effects without allowing self-comparisons into the fit."""
    if K.ndim!=3 or K.shape[1]!=K.shape[2] or K.shape[1]<4 or not np.isfinite(K).all():
        raise ValueError('Need finite support kernels')
    m=K.shape[1]
    a=K.astype(float,copy=True)
    idx=np.arange(m)
    a[:,idx,idx]=0.
    mean=a.sum(2)/(m-2)
    i,j=np.triu_indices(m,1)
    centered=a[:,i,j]-mean[:,i]-mean[:,j]+mean.sum(1,keepdims=True)/(m-1)
    return (centered/np.maximum(np.linalg.norm(centered,axis=1,keepdims=True),1.e-12)).T


def weights(K,k):
    m=K.shape[1]
    n=m//k
    if k<2 or n*k!=m or n<3 or K.shape!=(6,m,m):
        raise ValueError('Expected complete support groups for six kernels')
    y=np.arange(m)//k
    target=pair_vectors((y[:,None]==y[None,:])[None])[:,0]
    features=pair_vectors(K)
    direct=np.maximum(features.T@target,0.)
    # Normalized columns, n enrollment groups, nonnegative ridge coefficient 1/n.
    joint=nnls(np.vstack((features,np.eye(6)/np.sqrt(n))),np.r_[target,np.zeros(6)])[0]
    w=np.stack((direct,joint))
    if not np.isfinite(w).all() or np.any(w.sum(1)<=1.e-12):
        raise ValueError('No positive support alignment')
    return w/w.sum(1,keepdims=True)


def peaks(z,w):
    if (z.ndim!=3 or z.shape[1]!=6 or not np.isfinite(z).all() or w.shape!=(2,6)
            or not np.isfinite(w).all() or (w<0).any() or not np.allclose(w.sum(1),1.)):
        raise ValueError('Incompatible kernel responses or weights')
    weighted=np.einsum('ak,bkn->ban',w,z)
    return np.column_stack((z.mean(1).max(1),weighted.max(2)))


def episodes(K):
    if K.ndim!=3 or K.shape[0]!=6 or K.shape[1]!=K.shape[2] or K.shape[1]%5 or K.shape[1]<20:
        raise ValueError('Need five support packets per TX')
    ix=np.arange(K.shape[1]).reshape(-1,5)
    for f in range(5):
        q=ix[:,f]
        s=np.delete(ix,f,axis=1)
        for i in range(len(ix)):
            lib=np.delete(s,i,axis=0).ravel()
            g=K[:,lib][:,:,lib]
            w=weights(g,4)
            z=partial.responses(band.fit(g,4),K[:,q][:,:,lib],K[:,q,q])
            yield i,w,peaks(z,w)


def calibration(K):
    pos,neg=[],[]
    for i,_,p in episodes(K):
        pos.append(np.delete(p,i,axis=0))
        neg.append(p[i])
    a,b=np.concatenate(pos),np.stack(neg)
    var=(a.var(0)+b.var(0))/2.
    slope=np.divide(a.mean(0)-b.mean(0),var,out=np.zeros_like(var),where=var>1.e-12)
    return np.stack(((a.mean(0)+b.mean(0))/2.,slope))


def adjust(control,z,rule,w):
    return band.adjust(control,peaks(z,w),rule)


class Aligned(six.Six):
    version=VERSION

    def calibrate(self):
        self.params[f'align_{len(self.x)}']=weights(self.gram,5)
        return calibration(self.gram)

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                key=f'align_{n}'
                v=f[key]
                if (v.shape!=(2,6) or not np.isfinite(v).all() or (v<0).any() or
                        not np.allclose(v.sum(1),1.)):
                    raise ValueError('Invalid stored alignment')
                state.params[key]=v
        return state

    def combine(self,prior,h,z):
        n=len(self.x)
        update=adjust(prior[:,6],z,self.params[f'partial_{n}'],self.params[f'align_{n}'])
        return np.column_stack((prior[:,:4],update))

    def full(self,q):
        prior,h,w=Offset.trace(self,q)
        z=partial.responses(self.models,*six.grams(q,self.bank))
        return self.combine(prior,h,z),h,w,z


def cached_replay(root,cfg,state,ids):
    return replay_inputs(root,cfg,state,ids,six.ARMS)


class Membership(six.Membership):
    version,arms,primary,backend=VERSION,ARMS,PRIMARY,Aligned

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
