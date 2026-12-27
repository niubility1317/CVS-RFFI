"""Compare all packets of two names without treating their pairwise votes as independent."""
from functools import cached_property
import numpy as np

from . import named_hull as hull,named_views as views,named_support as prior,partial_identity as partial
from .cohort_offset import Offset
from .six_response import DEPTH,SPACE,encode,extract
from .named_hull import all_claims,recompute

VERSION='osr-named-vote-1'
ARMS=(*prior.ARMS[:5],'linear_link','soft_vote','rank_vote')
PRIMARY='rank_vote'


class Votes:
    def __init__(self,K,k):
        size=K.shape[-1]
        if k not in (4,5) or size%k or size<2*k or K.shape!=(6,size,size) or not np.isfinite(K).all():
            raise ValueError('Expected six support kernels, four or five shots each')
        self.k=k
        self.level=K.mean(0).diagonal().copy()
        self.ids=np.arange(size//k)

    def pairwise(self,cross,diag):
        if cross.shape!=(6,len(diag.T),len(self.level)) or diag.shape!=cross.shape[:2]:
            raise ValueError('Unexpected probe kernels')
        d=np.maximum(self.level+diag.mean(0)[:,None]-2.*cross.mean(0),0.)
        gap=d[:,None,:]-d[:,:,None]
        total=d[:,None,:]+d[:,:,None]
        soft=np.divide(gap,total,out=np.zeros_like(gap),where=total>1.e-12)
        order=np.sign(gap)
        order[abs(gap)<=1.e-12]=0.
        def mean(v):
            return v.reshape(len(v),len(self.ids),self.k,len(self.ids),self.k).mean((2,4))
        return np.stack((mean(soft),mean(order)),axis=1)

    def scores(self,cross,diag):
        pairs=self.pairwise(cross,diag)
        pairs[:,:,self.ids,self.ids]=np.inf
        return pairs.min(3)


def match(s,probes,bank,cross,diag):
    return Votes(bank,4).scores(cross,diag)


def fit_votes(a,b,n):
    # Match the RMS within-population SD of the extra two coordinates to the original twelve.
    v=.5*(a.var(0)+b.var(0))
    factor=np.ones(14)
    if v[12:].mean()>1.e-12:
        factor[12:]=np.sqrt(v[:12].mean()/v[12:].mean())
    w=views.fit_views(a*factor,b*factor,n)
    w[:14]*=factor
    return w


def rules(params,n):
    return params[f'joint_{n}'],params[f'soft_vote_{n}'],params[f'rank_vote_{n}']


class Ranked(views.Views):
    version=VERSION

    @cached_property
    def votes(self):
        return Votes(self.gram,5)

    def fit_nomination(self):
        super().fit_nomination()
        n=len(self.x)
        self.params[f'soft_vote_{n}'],self.params[f'rank_vote_{n}']=hull.calibration(self.gram,match,fitter=fit_votes)

    def full(self,q):
        history,h,w=Offset.trace(self,q)
        cross,diag=self.kernel(q,self.bank)
        z=partial.responses(self.models,cross,diag)
        extra=self.votes.scores(cross,diag)
        return self.combine(history,h,z),h,w,np.concatenate((z,extra),axis=1)

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                for name in ARMS[-2:]:
                    key=f'{name}_{n}'
                    if f[key].shape!=(16,) or not np.isfinite(f[key]).all():
                        raise ValueError('Invalid vote calibration')
                    state.params[key]=f[key]
        return state


class Membership(views.Membership):
    version,backend=VERSION,Ranked
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4),space=SPACE)


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)
