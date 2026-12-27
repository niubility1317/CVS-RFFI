"""Frozen ground counterparts with dispersion and optional same-packet view agreement."""
import numpy as np

from . import named_boundary as edge,named_support as prior,named_views as views
from . import named_ground as base
from .named_ground import DEPTH,encode,grams
from .named_hull import all_claims,recompute

VERSION='osr-named-spread-1'
SPACE=base.SPACE+'-spread-r125'
ARMS=(*prior.ARMS[:5],'linear_link','pamf_spread','pamf_paired')
PRIMARY='pamf_paired'


class Extract(base.Extract):
    branches=ARMS[-2:]


def rules(params,n):
    return params[f'joint_{n}'],params[f'pamf_spread_{n}'],params[f'pamf_paired_{n}']


class Spread(views.Views):
    version,depth=VERSION,DEPTH
    kernel=staticmethod(grams)

    def fit_nomination(self):
        n=len(self.x)
        for prefix,item in zip(('proxy','count','six','joint'),views.calibration(self.gram[:6]),strict=True):
            self.params[f'{prefix}_{n}']=item
        self.params[f'pamf_spread_{n}'],self.params[f'pamf_paired_{n}']=edge.calibration(self.gram)

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                for name,size in [('pamf_spread',16),('pamf_paired',16)]:
                    key=f'{name}_{n}'
                    if f[key].shape!=(size,) or not np.isfinite(f[key]).all():
                        raise ValueError('Invalid spread calibration')
                    state.params[key]=f[key]
        return state


class Membership(views.Membership):
    version,backend,space,depth=VERSION,Spread,SPACE,DEPTH
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4),space=SPACE)


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)
