"""Estimate shared structure across non-nominated templates from a single six-kernel field."""
import numpy as np

from . import named_pool as pool,named_support as prior,named_views as views
from .named_views import DEPTH,SPACE,encode,extract,cached_replay

VERSION='osr-named-moments-1'
ARMS=(*prior.ARMS[:5],'linear_link','diagonal_moment','cross_moment')
PRIMARY='cross_moment'


def moments(z):
    """Leave out each possible nomination using the centered scatter downdate."""
    if z.ndim!=3 or z.shape[1]!=6 or z.shape[2]<3 or not np.isfinite(z).all():
        raise ValueError('Expected six aligned fields with alternative templates')
    n=z.shape[2]
    x=z.transpose(0,2,1)
    u=x-x.mean(1,keepdims=True)
    scatter=(u.transpose(0,2,1)@u)[:,None]
    C=(scatter-(n/(n-1.))*u[:,:,:,None]*u[:,:,None,:])/(n-2.)
    d=np.maximum(C.diagonal(axis1=2,axis2=3),0.)
    scale=np.sqrt(d.sum(-1,keepdims=True))
    a,b=np.triu_indices(6,1)
    v=np.concatenate((d,np.sqrt(2.)*C[:,:,a,b]),axis=2)
    return np.divide(v,scale,out=np.zeros_like(v),where=scale>1.e-10)


def calibration(K):
    n=K.shape[1]//5
    positive,negative=[],[]
    for keep,i,z in pool.episodes(K):
        pick=z[:,1].argmax(1)
        x=views.pairs(z)[1]
        obs=np.concatenate((x,moments(z)),axis=2)[np.arange(n),pick]
        positive.append(obs[keep])
        negative.append(obs[i])
    a,b=np.concatenate(positive),np.stack(negative)
    return views.fit_views(a[:,:18],b[:,:18],n),views.fit_views(a,b,n)


def rules(params,n):
    return params[f'joint_{n}'],params[f'diagonal_{n}'],params[f'cross_moment_{n}']


def all_claims(base,z,rule):
    joint,diagonal,full=rule
    x=views.pairs(z)[1]
    context=np.concatenate((x,moments(z)),axis=2)
    lr=np.stack((x@joint[:12]+joint[12],
                 context[:,:,:18]@diagonal[:18]+diagonal[18],
                 context@full[:33]+full[33]),axis=2)
    return base[:,None,None]+.5*lr


def recompute(base,z,rule,pred):
    return np.column_stack((base,prior.lookup(all_claims(base,z,rule),pred)))


class Moments(views.Views):
    version=VERSION

    def fit_nomination(self):
        super().fit_nomination()
        n=len(self.x)
        self.params[f'diagonal_{n}'],self.params[f'cross_moment_{n}']=calibration(self.gram)

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                for name,size in [('diagonal',20),('cross_moment',35)]:
                    key=f'{name}_{n}'
                    if f[key].shape!=(size,) or not np.isfinite(f[key]).all():
                        raise ValueError('Invalid second-order calibration')
                    state.params[key]=f[key]
        return state


class Membership(views.Membership):
    version,backend=VERSION,Moments
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4),space=SPACE)


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)
