"""Studentized centroid separation using the observed spread along each pair of enrolled devices."""
from functools import cached_property
import numpy as np

from . import named_hull as hull,named_views as views,named_support as prior,partial_identity as partial
from .cohort_offset import Offset
from .six_response import DEPTH,SPACE,encode,extract
from .named_hull import all_claims,recompute

VERSION='osr-named-projected-1'
ARMS=(*prior.ARMS[:5],'linear_link','pooled_spread','pair_spread')
PRIMARY='pair_spread'


def differences(g):
    return np.maximum(g.diagonal()[:,None]+g.diagonal()-2.*g,0.)


class Projected:
    """Shared and direction-specific within-class variance in the same kernel space."""
    def __init__(self,K,k):
        size=K.shape[-1]
        if k not in (4,5) or size%k or size<2*k or K.shape!=(6,size,size) or not np.isfinite(K).all():
            raise ValueError('Expected six support kernels for four or five shots')
        n=size//k
        self.k=k
        self.ids=np.arange(n)
        h=K.mean(0).reshape(size,n,k).mean(2)
        centers=h.reshape(n,k,n).mean(1)
        self.level=centers.diagonal().copy()
        self.sep=differences(centers)
        residual=h-centers.repeat(k,axis=0)
        self.projected=differences(residual.T@residual/(n*(k-1)))
        active=self.sep>1.e-12
        self.unit=np.divide(self.projected,self.sep,out=np.zeros_like(self.sep),where=active)
        self.pooled=self.unit[active].mean() if active.any() else 0.
        self.var=np.stack((self.pooled*self.sep,self.projected))

    def scores(self,cross,diag):
        if cross.shape!=(6,len(diag.T),len(self.ids)*self.k) or diag.shape!=cross.shape[:2]:
            raise ValueError('Unexpected probe kernels')
        c=cross.mean(0).reshape(len(diag.T),len(self.ids),self.k).mean(2)
        d=np.maximum(self.level+diag.mean(0)[:,None]-2.*c,0.)
        diff=.5*(d[:,None,:]-d[:,:,None])
        decay=self.sep+d[:,:,None]
        # Both arms use the same radial attenuation before the saturating link.
        margin=diff*np.divide(self.sep,decay,out=np.zeros_like(diff),where=decay>1.e-12)
        den=np.sqrt(margin[:,None]**2+np.maximum(self.var,1.e-24))
        value=margin[:,None]/den
        value[:,:,self.ids,self.ids]=np.inf
        return value.min(3)


def match(s,probes,bank,cross,diag):
    return Projected(bank,4).scores(cross,diag)


def rules(params,n):
    return params[f'joint_{n}'],params[f'pooled_spread_{n}'],params[f'pair_spread_{n}']


class Separated(views.Views):
    version=VERSION

    @cached_property
    def projection(self):
        return Projected(self.gram,5)

    def fit_nomination(self):
        super().fit_nomination()
        n=len(self.x)
        self.params[f'pooled_spread_{n}'],self.params[f'pair_spread_{n}']=hull.calibration(self.gram,match)

    def full(self,q):
        history,h,w=Offset.trace(self,q)
        cross,diag=self.kernel(q,self.bank)
        z=partial.responses(self.models,cross,diag)
        extra=self.projection.scores(cross,diag)
        return self.combine(history,h,z),h,w,np.concatenate((z,extra),axis=1)

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                for name in ARMS[-2:]:
                    key=f'{name}_{n}'
                    if f[key].shape!=(16,) or not np.isfinite(f[key]).all():
                        raise ValueError('Invalid projected calibration')
                    state.params[key]=f[key]
        return state


class Membership(views.Membership):
    version,backend=VERSION,Separated
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4),space=SPACE)


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)
