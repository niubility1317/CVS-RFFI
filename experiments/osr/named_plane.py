"""Directional rival constraints with distance decay on a fixed six-view support bank."""
from functools import cached_property
import numpy as np

from . import named_hull as hull,named_views as views,named_support as prior,partial_identity as partial
from .cohort_offset import Offset
from .six_response import DEPTH,SPACE,encode,extract
from .named_hull import all_claims,recompute

VERSION='osr-named-plane-1'
ARMS=(*prior.ARMS[:5],'linear_link','neighbor_ratio','plane_margin')
PRIMARY='plane_margin'


class Constraints:
    """Each old support keeps its previous rival constraints and gains the new ones."""
    def __init__(self,K,k):
        size=K.shape[-1]
        if k not in (4,5) or size%k or size<2*k or K.shape!=(6,size,size) or not np.isfinite(K).all():
            raise ValueError('Expected four or five shots in six kernels')
        self.k=k
        g=K.mean(0)
        self.diag=g.diagonal().copy()
        self.separation=np.maximum(self.diag[:,None]+self.diag-2.*g,0.)
        labels=np.arange(size)//k
        self.same=labels[:,None]==labels

    def scores(self,cross,diag):
        if cross.shape!=(6,len(diag.T),len(self.diag)) or diag.shape!=cross.shape[:2]:
            raise ValueError('Unexpected probe kernels')
        d=np.maximum(self.diag+diag.mean(0)[:,None]-2.*cross.mean(0),0.)
        # Each matrix entry compares anchor a (row) to rival b (column).
        delta=d[:,None,:]-d[:,:,None]
        def score(denom):
            # v / sqrt(1+v^2) for v=delta/denom, neutral at a repeated point.
            scale=np.hypot(delta,denom)
            u=np.divide(delta,scale,out=np.zeros_like(delta),where=scale>1.e-12)
            u[:,self.same]=np.inf
            return u.min(2).reshape(len(d),-1,self.k).max(2)
        return np.stack((score(d[:,None,:]+d[:,:,None]),
                         score(self.separation+d[:,:,None])),axis=1)


def match(s,probes,bank,cross,diag):
    return Constraints(bank,4).scores(cross,diag)


def rules(params,n):
    return params[f'joint_{n}'],params[f'neighbor_ratio_{n}'],params[f'plane_margin_{n}']


class Planes(views.Views):
    version=VERSION

    @cached_property
    def constraints(self):
        return Constraints(self.gram,5)

    def fit_nomination(self):
        super().fit_nomination()
        n=len(self.x)
        self.params[f'neighbor_ratio_{n}'],self.params[f'plane_margin_{n}']=hull.calibration(self.gram,match)

    def full(self,q):
        history,h,w=Offset.trace(self,q)
        cross,diag=self.kernel(q,self.bank)
        z=partial.responses(self.models,cross,diag)
        extra=self.constraints.scores(cross,diag)
        return self.combine(history,h,z),h,w,np.concatenate((z,extra),axis=1)

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                for name in ARMS[-2:]:
                    key=f'{name}_{n}'
                    if f[key].shape!=(16,) or not np.isfinite(f[key]).all():
                        raise ValueError('Invalid plane calibration')
                    state.params[key]=f[key]
        return state


class Membership(views.Membership):
    version,backend=VERSION,Planes
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4),space=SPACE)


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)
