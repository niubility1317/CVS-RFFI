"""Score an enrolled set using genuine template matches against held-device probes."""
import numpy as np
from scipy.special import logsumexp

from . import named_views as views,named_support as prior,partial_identity as partial,band_span as band
from .named_views import DEPTH,SPACE,encode,extract,cached_replay

VERSION='osr-named-pool-1'
ARMS=(*prior.ARMS[:5],'joint_pair','uniform_pool','prior_pool')
PRIMARY='prior_pool'


def episodes(K):
    """Withhold one device and one packet position in every other device."""
    n=K.shape[1]//5
    ix=np.arange(n*5).reshape(n,5)
    for f in range(5):
        probes=ix[:,f]
        train=np.delete(ix,f,axis=1)
        for i in range(n):
            keep=np.delete(np.arange(n),i)
            s=train[keep].ravel()
            z=partial.responses(band.fit(K[:,s][:,:,s],4),K[:,probes][:,:,s],K[:,probes,probes])
            yield keep,i,z


def fit_match(K):
    good,unknown=[],[]
    for keep,i,z in episodes(K):
        x=views.pairs(z)[1]
        good.append(x[keep,np.arange(len(keep))])
        unknown.append(x[i])
    return views.fit_views(np.concatenate(good),np.concatenate(unknown),K.shape[1]//5)


def mixture(scores,prob):
    """log E[exp(score)] under the uniform and the nominated-name prior."""
    if scores.ndim!=2 or scores.shape[1]<2 or not np.isfinite(scores).all() or not 0.<=prob<=1.:
        raise ValueError('Invalid membership likelihood')
    n=scores.shape[1]
    total=logsumexp(scores,axis=1,keepdims=True)-np.log(n)
    uniform=np.broadcast_to(total,scores.shape)
    if prob==1.:
        return uniform,scores
    others=np.where(np.eye(n,dtype=bool),-np.inf,scores[:,None,:])
    alternative=logsumexp(others,axis=2)-np.log(n-1)
    if prob==0.:
        return uniform,alternative
    return uniform,np.logaddexp(np.log(prob)+scores,np.log1p(-prob)+alternative)


def rules(params,n):
    trials,hits,_=params[f'count_{n}']
    return params[f'joint_{n}'],params[f'match_{n}'],hits/trials


def all_claims(base,z,rule):
    joint,match,p=rule
    x=views.pairs(z)[1]
    control=np.tanh(.5*(x@joint[:12]+joint[12]))
    uniform,named=mixture(x@match[:12]+match[12],p)
    return base[:,None,None]+np.stack((control,.5*uniform,.5*named),axis=2)


def recompute(base,z,rule,pred):
    return np.column_stack((base,prior.lookup(all_claims(base,z,rule),pred)))


class Pool(views.Views):
    version=VERSION

    def fit_nomination(self):
        super().fit_nomination()
        self.params[f'match_{len(self.x)}']=fit_match(self.gram)

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                key=f'match_{n}'
                v=f[key]
                if v.shape!=(14,) or not np.isfinite(v).all():
                    raise ValueError('Invalid device-match state')
                state.params[key]=v
        return state


class Membership(views.Membership):
    version,backend=VERSION,Pool
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4),space=SPACE)


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)
