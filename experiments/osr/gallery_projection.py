"""Measure support for the registered set without assigning a query to one identity."""
import numpy as np
from scipy.optimize import nnls

from . import branch_correlation as branch
from .branch_correlation import SPACE, DEPTH, encode, extract
from .witness_persistence import cached_replay

VERSION='osr-gallery-projection-1'
ARMS=('quartet','peak_event','weighted','pa_event',
      'ray_set','span_set','gain_set','cone_set')
PRIMARY='cone_set'
PA=slice(branch.BLOCKS[0],sum(branch.BLOCKS[:2]))
RIDGE=1./5.


def coordinates(centers,queries=None):
    """Remaining centers define the origin; a deleted TX has no influence."""
    origin=centers.mean(0)
    c=branch.unit(centers-origin)
    gram=sum(c[:,k]@c[:,k].T for k in (0,1))/2.
    if queries is None:
        return gram
    q=branch.unit(queries-origin)
    return gram,sum(q[:,k]@c[:,k].T for k in (0,1))/2.


def projection(gram,cross):
    """Improvement in penalized squared error for one ray, the span and the cone."""
    n=len(gram)
    penalized=gram+np.eye(n)*RIDGE
    root=np.linalg.cholesky(penalized)
    target=np.linalg.solve(root,cross.T).T
    span=np.square(target).sum(1)
    ray=(np.square(np.maximum(cross,0.))/penalized.diagonal()).max(1)
    # L L^T=G+lambda I. The right-hand side is L^{-1} k.
    basis=root.T.copy()
    coef=np.stack([nnls(basis,y,maxiter=10*n)[0] for y in target])
    cone=(coef*cross).sum(1)
    if (not np.isfinite(cone).all() or np.any(cone<ray-1e-8) or np.any(cone>span+1e-8)):
        raise ValueError('Inconsistent projection order')
    return np.column_stack((ray,span,np.maximum(cone-ray,0.),cone))


def episodes(x):
    """Match the number of visible devices for a held known and a pseudo-unknown."""
    n=len(x)
    for f in range(x.shape[1]):
        centers=np.delete(x,f,axis=1).mean(1,dtype=float)
        probes=x[:,f].astype(float)
        for missing in range(n):
            keep=np.arange(n)!=missing
            gram,cross=coordinates(centers[keep],probes)
            value=projection(gram,cross)
            yield value[keep],value[missing]


def fit(x):
    positive,negative=zip(*episodes(x))
    a,b=np.vstack(positive),np.vstack(negative)
    pos,neg=a.mean(0),b.mean(0)
    var=.5*(a.var(0)+b.var(0))
    # Equal-prior, common-variance Gaussian log likelihood ratio per statistic.
    slope=np.divide(pos-neg,var,out=np.zeros_like(var),where=var>1e-12)
    return np.stack((pos,neg,var,slope))


def adjust(base,witness,gram,rule):
    values=projection(gram,witness[:,1])
    return base[:,None]+(values-.5*(rule[0]+rule[1]))*rule[3]


class Gallery(branch.Correlation):
    version=VERSION

    @classmethod
    def register(cls,batch,previous=None,params=None):
        state=super().register(batch,previous,params)
        n=len(state.x)
        state.params[f'gram_{n}']=coordinates(state.centers[:,:,PA])
        state.params[f'rule_{n}']=fit(branch.unfold(state.x)[:,:,:,PA])
        return state

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as data:
            for n in state.counts:
                for key,shape in [('gram',(n,n)),('rule',(4,4))]:
                    name=f'{key}_{n}'
                    value=data[name]
                    if value.shape!=shape or not np.isfinite(value).all():
                        raise ValueError('Invalid calibration or registered Gram matrix')
                    state.params[name]=value
        return state

    def replay(self,quartet,stages):
        scores,evidence,witness=super().replay(quartet,stages)
        n=len(self.x)
        columns=scores[:,[0,1,2,6]]
        new=adjust(columns[:,3],witness,self.params[f'gram_{n}'],self.params[f'rule_{n}'])
        return np.column_stack((columns,new)),evidence,witness


class Membership(branch.Membership):
    version,arms,primary,backend=VERSION,ARMS,PRIMARY,Gallery

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
