"""Retain or intersect the blind R99 acceptance regions of each enrolled name."""
from functools import cached_property
from types import SimpleNamespace
import numpy as np

from . import named_views as views,named_link as link,named_support as prior
from .named_views import DEPTH,SPACE,encode,extract

VERSION='osr-named-history-1'
ARMS=(*prior.ARMS[:5],'linear_link','birth_score','history_min')
PRIMARY='history_min'


def rules(params,n):
    return params[f'joint_{n}'],int(params[f'prior_count_{n}'].item())


def all_claims(base,z,rule):
    coeff,last=rule
    if z.ndim!=3 or z.shape[:2]!=(len(base),8) or not 0<=last<z.shape[2] or not np.isfinite(z).all():
        raise ValueError('Invalid candidate history')
    current=link.all_claims(base,z[:,:6],coeff)[:,:,2]
    birth=current.copy()
    smallest=current.copy()
    birth[:,:last]=z[:,6,:last]
    smallest[:,:last]=np.minimum(current[:,:last],z[:,7,:last])
    return np.stack((current,birth,smallest),axis=2)


def recompute(base,z,rule,pred):
    return np.column_stack((base,prior.lookup(all_claims(base,z,rule),pred)))


def update(state,last,base,claim):
    n=claim.shape[1]
    state[:,:,last:n]=claim[:,None,last:n]
    state[:,1,:last]=np.minimum(state[:,1,:last],claim[:,:last])


def pack(now,past,accumulate):
    """Each earlier library sees the same single probe, with no nomination or prior decision input."""
    s,h,w,z=now
    state=np.zeros((len(z),2,z.shape[2]),dtype=float)
    last=0
    for library,output in past:
        n=len(library.x)
        if not last<n<z.shape[2]:
            raise ValueError('Invalid prefix order')
        prior_scores,_,_,fields=output
        claim=link.all_claims(prior_scores[:,4],fields,link.rules(library.params,n))[:,:,2]
        accumulate(state,last,prior_scores[:,4],claim)
        last=n
    return s,h,w,np.concatenate((z,state),axis=1)


class History(views.Views):
    version=VERSION
    accumulate=staticmethod(update)

    def fit_nomination(self):
        super().fit_nomination()
        self.params[f'prior_count_{len(self.x)}']=np.array(self.counts[-2] if len(self.counts)>1 else 0)

    @cached_property
    def previous(self):
        return [views.Views(self.x[:n],self.counts[:j],self.cuts[:j],self.audit[:j],self.params)
                for j,n in enumerate(self.counts[:-1],1)]

    def full(self,q):
        return pack(super().full(q),((library,library.full(q)) for library in self.previous),self.accumulate)

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            last=0
            for n in state.counts:
                key=f'prior_count_{n}'
                if f[key].shape!=() or f[key].item()!=last:
                    raise ValueError('Unexpected history prefix')
                state.params[key]=f[key]
                last=n
        return state


def cached_replay(root,cfg,state,ids):
    now=views.cached_replay(root,cfg,state,ids)
    def earlier():
        for library in state.gate.previous:
            prefix=SimpleNamespace(gate=library,names=state.names[:len(library.x)],space=SPACE)
            yield library,views.cached_replay(root,cfg,prefix,ids)
    return pack(now,earlier(),state.gate.accumulate)


class Membership(views.Membership):
    version,backend=VERSION,History
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4),space=SPACE)


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)
    with np.load(folder/f'state-{n}.npz',allow_pickle=False) as state:
        last=rules(state,n)[1]
    if last:
        with np.load(folder/f'choices-{last}.npz',allow_pickle=False) as old:
            if (not np.array_equal(old['ids'],gate['ids']) or not np.array_equal(old['names'],gate['names'][:last])
                    or not np.allclose(gate['predictive'][:,6:,:last].transpose(0,2,1),
                                       old['claims'][:,:,1:],atol=1.e-9,rtol=1.e-9)):
                raise ValueError('Old claim histories do not reproduce the earlier blind table')
