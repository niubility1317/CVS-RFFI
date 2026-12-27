"""Update each support radius with the newest rival devices in a fixed six-view space."""
from functools import cached_property
import numpy as np

from . import named_hull as hull,named_views as views,named_support as prior,partial_identity as partial
from .cohort_offset import Offset
from .six_response import DEPTH,SPACE,encode,extract
from .named_hull import all_claims,recompute

VERSION='osr-named-radius-1'
ARMS=(*prior.ARMS[:5],'linear_link','shared_radius','local_radius')
PRIMARY='local_radius'


class Neighborhood:
    """Squared half-distance to the nearest other-device packet. No fitting on the probe."""
    def __init__(self,K,k):
        size=K.shape[-1]
        if k not in (4,5) or size%k or size<2*k or K.shape!=(6,size,size) or not np.isfinite(K).all():
            raise ValueError('Expected just the available four- or five-shot support kernels')
        self.k=k
        gram=K.mean(0)
        self.diag=gram.diagonal().copy()
        distances=np.maximum(self.diag[:,None]+self.diag-2.*gram,0.)
        labels=np.arange(size)//k
        distances[labels[:,None]==labels]=np.inf
        self.local=distances.min(1)/4.
        self.shared=self.local.mean()

    def scores(self,cross,diag):
        if cross.shape!=(6,len(diag.T),len(self.local)) or diag.shape!=cross.shape[:2]:
            raise ValueError('Unexpected probe kernel layout')
        d=np.maximum(self.diag+diag.mean(0)[:,None]-2.*cross.mean(0),0.)
        def peak(r):
            # Coincident rival points have radius zero. At a tie return a neutral margin.
            s=np.divide(r-d,r+d,out=np.zeros_like(d),where=r+d>1.e-12)
            return s.reshape(len(d),-1,self.k).max(2)
        return np.stack((peak(self.shared),peak(self.local)),axis=1)


def match(s,probes,bank,cross,diag):
    return Neighborhood(bank,4).scores(cross,diag)


def rules(params,n):
    return params[f'joint_{n}'],params[f'shared_radius_{n}'],params[f'local_radius_{n}']


class Radius(views.Views):
    version=VERSION

    @cached_property
    def neighborhood(self):
        return Neighborhood(self.gram,5)

    def fit_nomination(self):
        super().fit_nomination()
        n=len(self.x)
        self.params[f'shared_radius_{n}'],self.params[f'local_radius_{n}']=hull.calibration(self.gram,match)

    def full(self,q):
        history,h,w=Offset.trace(self,q)
        cross,diag=self.kernel(q,self.bank)
        z=partial.responses(self.models,cross,diag)
        extra=self.neighborhood.scores(cross,diag)
        return self.combine(history,h,z),h,w,np.concatenate((z,extra),axis=1)

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                for name in ARMS[-2:]:
                    key=f'{name}_{n}'
                    if f[key].shape!=(16,) or not np.isfinite(f[key]).all():
                        raise ValueError('Invalid registration-radius calibration')
                    state.params[key]=f[key]
        return state


class Membership(views.Membership):
    version,backend=VERSION,Radius
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4),space=SPACE)


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)
