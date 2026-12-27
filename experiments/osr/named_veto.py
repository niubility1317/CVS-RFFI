"""Allow an earlier prefix to veto a name only if both verification terms were negative."""
import numpy as np

from . import named_history as history,named_link as link,named_support as prior
from .named_history import DEPTH,SPACE,encode,extract,cached_replay,rules

VERSION='osr-named-veto-1'
ARMS=(*prior.ARMS[:5],'linear_link','history_min','both_veto')
PRIMARY='both_veto'


def update(state,last,base,claim):
    # The weaker historical restriction is 2 max(b, claim-b), always >= claim.
    n=claim.shape[1]
    values=np.stack((claim,claim+abs(2.*base[:,None]-claim)),axis=1)
    state[:,:,last:n]=values[:,:,last:n]
    state[:,:,:last]=np.minimum(state[:,:,:last],values[:,:,:last])


def all_claims(base,z,rule):
    coeff,last=rule
    if z.ndim!=3 or z.shape[:2]!=(len(base),8) or not 0<=last<z.shape[2] or not np.isfinite(z).all():
        raise ValueError('Invalid candidate history')
    current=link.all_claims(base,z[:,:6],coeff)[:,:,2]
    limits=np.repeat(current[:,None],2,axis=1)
    limits[:,:,:last]=np.minimum(limits[:,:,:last],z[:,6:,:last])
    return np.concatenate((current[:,:,None],limits.transpose(0,2,1)),axis=2)


def recompute(base,z,rule,pred):
    return np.column_stack((base,prior.lookup(all_claims(base,z,rule),pred)))


class Veto(history.History):
    version=VERSION
    accumulate=staticmethod(update)


class Membership(history.Membership):
    version,backend=VERSION,Veto
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4),space=SPACE)


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)
    with np.load(folder/f'state-{n}.npz',allow_pickle=False) as state:
        last=rules(state,n)[1]
        if not last:
            return
        prior_count=rules(state,last)[1]
    with np.load(folder/f'choices-{last}.npz',allow_pickle=False) as old:
        before=old['predictive'][:,6:].copy()
        update(before,prior_count,old['score'][:,4],old['claims'][:,:,0])
        if (not np.array_equal(old['ids'],gate['ids']) or not np.array_equal(old['names'],gate['names'][:last])
                or not np.allclose(gate['predictive'][:,6:,:last],before,atol=1.e-9,rtol=1.e-9)):
            raise ValueError('Changed prefix veto evidence')
