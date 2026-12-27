"""Matched link-function comparison on the identical R96 support-only likelihood."""
import numpy as np
from . import named_views as views,named_support as prior
from .named_views import DEPTH,SPACE,encode,extract,cached_replay

VERSION='osr-named-link-1'
ARMS=(*prior.ARMS[:5],'joint_pair','soft_link','linear_link')
PRIMARY='linear_link'


def rules(params,n):
    return params[f'joint_{n}']


def all_claims(base,z,rule):
    x=views.pairs(z)[1]
    d=.5*(x@rule[:12]+rule[12])
    return base[:,None,None]+np.stack((np.tanh(d),np.arcsinh(d),d),axis=2)


def recompute(base,z,rule,pred):
    return np.column_stack((base,prior.lookup(all_claims(base,z,rule),pred)))


class Link(views.Views):
    version=VERSION


class Membership(views.Membership):
    version,backend=VERSION,Link
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4),space=SPACE)


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)
