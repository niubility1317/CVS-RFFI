"""Two-component known-device evidence against an excluded-device background."""
import numpy as np
from . import named_proxy as proxy,named_support as prior
from .named_support import DEPTH,SPACE,encode,extract,cached_replay

VERSION='osr-named-mixture-1'
ARMS=(*prior.ARMS[:5],'named_plus','proxy_pair','known_mixture')
PRIMARY='known_mixture'


def components(a,b,correct,n):
    """Preserve R91 covariance and null; only split the known mean and add empirical priors."""
    if correct.dtype.kind!='b' or correct.shape!=(len(a),):
        raise ValueError('Unpaired nomination flags')
    cov=proxy.common_covariance(a,b,n)
    null=b.mean(0)
    rows=[]
    for keep in (correct,~correct):
        p=keep.mean()
        # An absent group has exactly zero probability, not a fitted virtual template.
        if p==0.:
            rows.append([0.,0.,0.,0.])
            continue
        mu=a[keep].mean(0)
        w=np.linalg.solve(cov,mu-null)
        rows.append([*w,-.5*w@(mu+null),p])
    return np.array(rows)


def log_components(x,model):
    if (model.shape!=(2,4) or not np.isfinite(model).all() or (model[:,3]<0.).any() or
            not np.isclose(model[:,3].sum(),1.)):
        raise ValueError('Invalid known-device mixture')
    log_prior=np.full(2,-np.inf)
    np.log(model[:,3],out=log_prior,where=model[:,3]>0.)
    return x@model[:,:2].T+model[:,2]+log_prior


def rules(params,n):
    return proxy.rules(params,n),params[f'components_{n}']


def all_claims(base,z,rule):
    old,model=rule
    control=proxy.all_claims(base,z,old)
    v=z.mean(1)
    x=np.stack((v,proxy.rivals(v)),axis=2)
    llr=np.logaddexp.reduce(log_components(x,model),axis=2)
    return np.stack((control[:,:,0],control[:,:,2],base[:,None]+np.tanh(.5*llr)),axis=2)


def recompute(base,z,rule,pred):
    return np.column_stack((base,prior.lookup(all_claims(base,z,rule),pred)))


class Mixture(proxy.Proxy):
    version=VERSION

    def fit_nomination(self):
        n=len(self.x)
        positives,negatives,hits=zip(*proxy.episodes(self.gram))
        a,b,correct=np.concatenate(positives),np.stack(negatives),np.concatenate(hits)
        self.params[f'proxy_{n}']=proxy.fit(a,b,n)
        self.params[f'count_{n}']=np.array([len(correct),correct.sum(),len(b)],dtype=np.int64)
        self.params[f'components_{n}']=components(a,b,correct,n)

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                key=f'components_{n}'
                log_components(np.zeros((1,2)),f[key])
                state.params[key]=f[key]
        return state


class Membership(proxy.Membership):
    version,backend=VERSION,Mixture
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4))


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)
