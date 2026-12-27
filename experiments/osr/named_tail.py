"""Separately release negative and positive saturation of the claim correction."""
import numpy as np
from . import named_support as prior
from .named_support import DEPTH,SPACE,encode,extract,cached_replay

VERSION='osr-named-tail-1'
ARMS=(*prior.ARMS[:5],'named_plus','named_negative','named_linear')
PRIMARY='named_linear'


def all_claims(base,z,rule):
    previous=prior.all_claims(base,z,rule)
    d=.5*previous[:,:,0]
    linear=base[:,None]+d
    negative=np.where(d<0,linear,previous[:,:,1])
    return np.stack((previous[:,:,1],negative,linear),axis=2)


def recompute(base,z,rule,pred):
    return np.column_stack((base,prior.lookup(all_claims(base,z,rule),pred)))


class Tail(prior.Named):
    version=VERSION


class Membership(prior.Membership):
    version,backend=VERSION,Tail
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4))


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute)
