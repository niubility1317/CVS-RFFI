"""Distinguish extra protection of correct identities from a global prior shift."""
import numpy as np
from . import named_mixture as mix,named_support as prior
from .named_support import DEPTH,SPACE,encode,extract,cached_replay
from .named_mixture import rules

VERSION='osr-named-cost-1'
ARMS=(*prior.ARMS[:5],'known_mixture','claim_cost','balanced_cost')
PRIMARY='balanced_cost'
# A correct rejection mistake spends both known error budgets (10% and 2%).
FACTOR=1.+.10/.02


def costs(logs,prior_hit):
    if logs.shape[-1]!=2 or not 0.<=prior_hit<=1.:
        raise ValueError('Wrong cost inputs')
    lhit,lmiss=logs[...,0],logs[...,1]
    original=np.logaddexp(lhit,lmiss)
    risk=np.logaddexp(lhit+np.log(FACTOR),lmiss)
    centered=risk-np.log1p((FACTOR-1.)*prior_hit)
    return np.stack((original,risk,centered),axis=-1)


def all_claims(base,z,rule):
    _,model=rule
    v=z.mean(1)
    x=np.stack((v,mix.proxy.rivals(v)),axis=2)
    changes=costs(mix.log_components(x,model),model[0,3])
    return base[:,None,None]+np.tanh(.5*changes)


def recompute(base,z,rule,pred):
    return np.column_stack((base,prior.lookup(all_claims(base,z,rule),pred)))


class Cost(mix.Mixture):
    version=VERSION


class Membership(mix.Membership):
    version,backend=VERSION,Cost
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4))


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)
