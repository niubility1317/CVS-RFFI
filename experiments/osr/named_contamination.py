"""Attenuate candidate evidence with the packet's own repeated-signal fraction."""
import numpy as np

from . import named_quality as quality,named_views as views,named_support as prior
from .named_quality import DEPTH,SPACE,encode,extract
from .growth_sign import replay_inputs

VERSION='osr-named-contamination-1'
ARMS=(*prior.ARMS[:5],'linear_link','noise_scale','noise_mixture')
PRIMARY='noise_mixture'


def fraction(t):
    # Seven periods, one complex mean per frequency. This is a proxy on colored channels.
    return np.clip(1.-(7./6.)*(np.exp(np.minimum(t,1.))-1.e-8),0.,1.)


def mixture(odds,rho):
    # log((a exp(l)+b)/(b exp(l)+a)); common normalizer cancels.
    a=np.log1p(rho)
    with np.errstate(divide='ignore'):
        b=np.log1p(-rho)
    return np.logaddexp(a+odds,b)-np.logaddexp(b+odds,a)


def rules(params,n):
    return params[f'joint_{n}']


def all_claims(base,z,rule):
    if z.ndim!=3 or z.shape[1]!=7 or not np.isfinite(z).all() or not np.all(z[:,6]==z[:,6,:1]):
        raise ValueError('One quality value per packet required')
    x=views.pairs(z[:,:6])[1]
    linear=x@rule[:12]+rule[12]
    rho=fraction(z[:,6,:1])
    return base[:,None,None]+.5*np.stack((linear,rho*linear,mixture(linear,rho)),axis=2)


def recompute(base,z,rule,pred):
    return np.column_stack((base,prior.lookup(all_claims(base,z,rule),pred)))


class Reliable(quality.Quality):
    version=VERSION


def cached_replay(root,cfg,state,ids):
    return replay_inputs(root,cfg,state,ids,quality.ARMS)


class Membership(views.Membership):
    version,backend,space,depth=VERSION,Reliable,SPACE,DEPTH
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4),space=SPACE)


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)
