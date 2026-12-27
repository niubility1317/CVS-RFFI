"""Remove support-template attraction and the common probe offset from absolute angles."""
import numpy as np

from . import angular_depth as depth,partial_identity as partial,band_span as band
from .angular_depth import DEPTH,SPACE,encode,extract
from .growth_sign import replay_inputs
from .cohort_offset import Offset

VERSION='osr-angular-offset-1'
ARMS=(*depth.ARMS[:5],'template_center','probe_center','double_center')
PRIMARY='double_center'


def template_bias(r):
    """Least squares on all directed, off-diagonal TX pairs, with sum-zero row/column effects."""
    n=len(r)
    if n<3 or r.shape!=(n,n) or not np.isfinite(r).all():
        raise ValueError('Need three or more registered devices')
    x=np.where(np.eye(n,dtype=bool),0.,r)
    rows,cols=x.sum(1)/(n-1),x.sum(0)/(n-1)
    mean=rows.mean()
    return (cols-mean+(rows-mean)/(n-1))/(1.-1./(n-1)**2)


def structure(K,k):
    n=K.shape[1]//k
    z=depth.responses(K,K,K.diagonal(axis1=1,axis2=2),k)
    return z[:,2:].mean(1).reshape(n,k,n).mean(1)


def peaks(z,bias):
    if z.ndim!=3 or z.shape[1]!=4 or bias.shape!=(z.shape[2],) or not np.isfinite(z).all():
        raise ValueError('Wrong angular registration')
    a=z[:,2:].mean(1)
    adjusted=a-bias
    return np.column_stack((adjusted.max(1),a.max(1)-a.mean(1),adjusted.max(1)-adjusted.mean(1)))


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
        r=structure(gallery,4)
        z=depth.responses(gallery,K[:,probes][:,:,s],K[:,probes,probes],4)
        for i in range(n):
            keep=np.arange(n)!=i
            bias=template_bias(r[keep][:,keep])
            scores=peaks(z[:,:,keep],bias)
            pos.append(scores[keep])
            neg.append(scores[i])
    a,b=np.concatenate(pos),np.stack(neg)
    var=(a.var(0)+b.var(0))/2.
    slope=np.divide(a.mean(0)-b.mean(0),var,out=np.zeros_like(var),where=var>1.e-12)
    return np.stack(((a.mean(0)+b.mean(0))/2.,slope)),template_bias(structure(K,5))


def adjust(control,z,rule,bias):
    return band.adjust(control,peaks(z,bias),rule)


class Centered(depth.Depth):
    version=VERSION

    @classmethod
    def register(cls,batch,previous=None,params=None):
        state=super().register(batch,previous,params)
        n=len(state.x)
        state.params[f'cal_angle_{n}'],state.params[f'angle_bias_{n}']=calibration(state.gram)
        return state

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as data:
            for n in state.counts:
                for tag,shape in [('cal_angle',(2,3)),('angle_bias',(n,))]:
                    key=f'{tag}_{n}'
                    v=data[key]
                    if v.shape!=shape or not np.isfinite(v).all():
                        raise ValueError('Invalid angle adjustment')
                    state.params[key]=v
        return state

    def combine(self,prior,h,z):
        n=len(self.x)
        update=adjust(prior[:,6],z,self.params[f'cal_angle_{n}'],self.params[f'angle_bias_{n}'])
        return np.column_stack((prior[:,:4],update))

    def full(self,q):
        prior,h,w=Offset.trace(self,q)
        z=depth.responses(self.gram,*partial.grams(q,self.bank),5)
        return self.combine(prior,h,z),h,w,z


def cached_replay(root,cfg,state,ids):
    return replay_inputs(root,cfg,state,ids,depth.ARMS)


class Membership(depth.Membership):
    version,arms,primary,backend=VERSION,ARMS,PRIMARY,Centered

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
