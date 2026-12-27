"""Template-conditioned likelihood ratios with held-TX and held-shot statistics."""
import numpy as np
from scipy.special import logsumexp

from . import partial_identity as base, band_span as band
from .partial_identity import DEPTH,SPACE,encode,extract
from .growth_sign import replay_inputs
from .cohort_offset import Offset

VERSION='osr-template-density-1'
ARMS=(*base.ARMS[:5],'partial_linked','shared_pairs','template_pairs')
PRIMARY='template_pairs'


def observations(K):
    """Average genuine views over exclusions before estimating five-shot uncertainty."""
    if K.ndim!=3 or K.shape[0]!=2 or K.shape[1]!=K.shape[2] or K.shape[1]%5 or K.shape[1]<20:
        raise ValueError('Incomplete paired support kernels')
    n=K.shape[1]//5
    ix=np.arange(n*5).reshape(n,5)
    pos=np.zeros((n,5,2))
    neg=np.zeros((n,n-1,5,2))
    count=np.zeros(n,dtype=int)
    for f in range(5):
        probe=ix[:,f]
        train=np.delete(ix,f,axis=1)
        for j in range(n):
            ids=np.delete(np.arange(n),j)
            b=train[ids].ravel()
            models=band.fit(K[:,b][:,:,b],4)
            z=base.responses(models,K[:,probe][:,:,b],K[:,probe,probe])
            pos[ids,f]+=z[ids,:,np.arange(n-1)]/(n-1)
            # Compress omitted-TX indices so negative replicates stay grouped by device.
            neg[ids,j-(ids<j),f]=z[j].T
            count[ids[z[j].mean(0).argmax()]]+=1
    return pos,neg,count


def location(samples):
    """Shrink the two-dimensional mean using independent replicate groups."""
    centers=samples.mean(1)
    overall=centers.mean(0)
    dispersion=centers.var(0,ddof=1).sum()
    noise=samples.var(1,ddof=1).sum(1).mean()/samples.shape[1]
    reliability=max(0.,1.-noise/dispersion) if dispersion>0 else 0.
    return overall,reliability,overall+reliability*(centers-overall)


def fit(pos,neg):
    a,ra,own=location(pos)
    b,rb,other=location(neg.mean(2))
    # Identical covariance in the two comparisons isolates the effect of centering.
    p=pos.reshape(-1,2)-a
    q=neg.reshape(-1,2)-b
    cov=(p.T@p/len(p)+q.T@q/len(q))/2.
    inverse=np.linalg.pinv(cov,hermitian=True)
    means=np.stack((np.broadcast_to(a,own.shape),own))
    null=np.stack((np.broadcast_to(b,other.shape),other))
    slope=(means-null)@inverse
    offset=-.5*np.sum(slope*(means+null),axis=-1)
    return np.concatenate((slope,offset[...,None]),axis=-1),np.array([ra,rb])


def log_ratios(z,rule):
    if z.ndim!=3 or z.shape[1]!=2 or rule.shape!=(2,z.shape[2],3) or not np.isfinite(z).all():
        raise ValueError('Wrong bivariate observations')
    return np.einsum('qvn,anv->qan',z,rule[:,:,:2])+rule[:,:,2]


def adjust(control,z,cal,rule):
    ref=base.adjust(control,z,cal)[:,-1]
    scores=log_ratios(z,rule)
    margin=logsumexp(scores,axis=2)-np.log(z.shape[2])
    return np.column_stack((control,ref,control[:,None]+np.tanh(.5*margin)))


class Density(base.Partial):
    version=VERSION

    @classmethod
    def register(cls,batch,previous=None,params=None):
        state=super().register(batch,previous,params)
        n=len(state.x)
        pos,neg,count=observations(state.gram)
        rule,alpha=fit(pos,neg)
        state.params[f'density_{n}']=rule
        state.params[f'alpha_{n}']=alpha
        state.params[f'donor_{n}']=np.column_stack((pos.mean(1),neg.mean((1,2)),count))
        return state

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                for prefix,shape in [('density',(2,n,3)),('alpha',(2,)),('donor',(n,5))]:
                    key=f'{prefix}_{n}'
                    value=f[key]
                    if value.shape!=shape or not np.isfinite(value).all():
                        raise ValueError('Invalid template parameters')
                    state.params[key]=value
        return state

    def combine(self,prior,h,z):
        n=len(self.x)
        result=adjust(prior[:,6],z,self.params[f'partial_{n}'],self.params[f'density_{n}'])
        return np.column_stack((prior[:,:4],result))

    def full(self,q):
        prior,h,w=Offset.trace(self,q)
        z=base.responses(self.models,*base.grams(q,self.bank))
        return self.combine(prior,h,z),h,w,z


def cached_replay(root,cfg,state,ids):
    return replay_inputs(root,cfg,state,ids,base.ARMS)


class Membership(base.Membership):
    version,arms,primary,backend=VERSION,ARMS,PRIMARY,Density

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
