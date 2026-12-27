"""Match the entire centered enrollment response under a shared unknown null."""
import numpy as np

from . import angular_depth as depth,angular_offset as center,partial_identity as partial,band_span as band
from .angular_depth import DEPTH,SPACE,encode,extract
from .growth_sign import replay_inputs
from .cohort_offset import Offset

VERSION='osr-angular-signature-1'
ARMS=(*depth.ARMS[:5],'double_center','angular_spike','angular_signature')
PRIMARY='angular_signature'


def remove_mean(x):
    return x-x.mean(axis=-1,keepdims=True)


def signatures(r):
    """Reconstruct own expected angle by symmetry, not by including a probe in its template."""
    n=len(r)
    bias=center.template_bias(r)
    a=r.copy()
    np.fill_diagonal(a,0.)
    full=remove_mean(a-bias)
    # The same on-template excess relative to the mean of all other responses.
    gains=np.diag(full)*n/(n-1.)
    spike=remove_mean(np.diag(gains))
    return np.vstack((bias,spike,full))


def matched(x,means):
    # Half the improvement in squared error compared with the origin.
    return x@means.T-.5*np.sum(means**2,axis=1)


def evidence(z,model):
    if z.ndim!=3 or z.shape[1]!=4 or not np.isfinite(z).all():
        raise ValueError('Wrong evidence channels')
    n=z.shape[2]
    if model.shape!=(1+2*n,n) or not np.isfinite(model).all():
        raise ValueError('Incompatible response model')
    x=remove_mean(z[:,2:].mean(1)-model[0])
    return np.stack((x,matched(x,model[1:n+1]),matched(x,model[n+1:])),axis=1)


def peaks(z,model):
    return evidence(z,model).max(2)


def calibration(K):
    if K.ndim!=3 or K.shape[0]!=2 or K.shape[1]!=K.shape[2] or K.shape[1]%5 or K.shape[1]<20:
        raise ValueError('Need complete five-shot support kernels')
    n=K.shape[1]//5
    ix=np.arange(n*5).reshape(n,5)
    pos,neg=[],[]
    for f in range(5):
        probes=ix[:,f]
        s=np.delete(ix,f,axis=1).ravel()
        gallery=K[:,s][:,:,s]
        r=center.structure(gallery,4)
        z=depth.responses(gallery,K[:,probes][:,:,s],K[:,probes,probes],4)
        for i in range(n):
            keep=np.arange(n)!=i
            model=signatures(r[keep][:,keep])
            scores=peaks(z[:,:,keep],model)
            pos.append(scores[keep])
            neg.append(scores[i])
    a,b=np.concatenate(pos),np.stack(neg)
    var=(a.var(0)+b.var(0))/2.
    slope=np.divide(a.mean(0)-b.mean(0),var,out=np.zeros_like(var),where=var>1.e-12)
    return np.stack(((a.mean(0)+b.mean(0))/2.,slope)),signatures(center.structure(K,5))


def adjust(control,z,rule,model):
    return band.adjust(control,peaks(z,model),rule)


class Signature(depth.Depth):
    version=VERSION

    @classmethod
    def register(cls,batch,previous=None,params=None):
        state=super().register(batch,previous,params)
        n=len(state.x)
        state.params[f'sig_cal_{n}'],state.params[f'sig_model_{n}']=calibration(state.gram)
        return state

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as data:
            for n in state.counts:
                for tag,shape in [('sig_cal',(2,3)),('sig_model',(1+2*n,n))]:
                    key=f'{tag}_{n}'
                    v=data[key]
                    if v.shape!=shape or not np.isfinite(v).all():
                        raise ValueError('Invalid angle adjustment')
                    state.params[key]=v
        return state

    def combine(self,prior,h,z):
        n=len(self.x)
        update=adjust(prior[:,6],z,self.params[f'sig_cal_{n}'],self.params[f'sig_model_{n}'])
        return np.column_stack((prior[:,:4],update))

    def full(self,q):
        prior,h,w=Offset.trace(self,q)
        z=depth.responses(self.gram,*partial.grams(q,self.bank),5)
        return self.combine(prior,h,z),h,w,z


def cached_replay(root,cfg,state,ids):
    return replay_inputs(root,cfg,state,ids,depth.ARMS)


class Membership(depth.Membership):
    version,arms,primary,backend=VERSION,ARMS,PRIMARY,Signature

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
