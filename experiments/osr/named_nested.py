"""Honest calibration of nomination and alternative mixtures using nested device exclusion."""
from itertools import combinations
import numpy as np

from . import named_pool as pool,named_support as prior,named_views as views,named_mixture as mix
from .named_pool import DEPTH,SPACE,encode,extract,cached_replay

VERSION='osr-named-nested-1'
ARMS=(*prior.ARMS[:5],'joint_pair','nested_joint','nested_split')
PRIMARY='nested_split'


def response(K,train,probes):
    bank=train.ravel()
    return pool.partial.responses(pool.band.fit(K[:,bank][:,:,bank],train.shape[1]),
                                  K[:,probes][:,:,bank],K[:,probes,probes])


def inner_models(K,train):
    """For each outer deletion i, fit from the other device rows and four outer shots only."""
    n,k=train.shape
    pos=[[] for _ in range(n)]
    neg=[[] for _ in range(n)]
    for f in range(k):
        remaining=np.delete(train,f,axis=1)
        for i,j in combinations(range(n),2):
            keep=np.delete(np.arange(n),[i,j])
            # Both deletions have the same 3-shot library. Each probe is scored independently.
            x=views.pairs(response(K,remaining[keep],train[:,f]))[1]
            matches=x[keep,np.arange(n-2)]
            for outer,inner in ((i,j),(j,i)):
                pos[outer].append(matches)
                neg[outer].append(x[inner])
    return [views.fit_views(np.concatenate(a),np.concatenate(b),n-1) for a,b in zip(pos,neg,strict=True)]


def paired(z,model):
    values=views.pairs(z)[1]@model[:12]+model[12]
    alternative=pool.mixture(values,0.)[1]
    return np.stack((values,alternative),axis=2)


def calibration(K):
    n=K.shape[1]//5
    ix=np.arange(n*5).reshape(n,5)
    positives,negatives,hits=[],[],[]
    for f in range(5):
        train=np.delete(ix,f,axis=1)
        for i,model in enumerate(inner_models(K,train)):
            keep=np.delete(np.arange(n),i)
            z=response(K,train[keep],ix[:,f])
            pick=z[:,1].argmax(1)
            obs=paired(z,model)[np.arange(n),pick]
            positives.append(obs[keep])
            negatives.append(obs[i])
            hits.append(keep[pick[keep]]==keep)
    a,b,correct=np.concatenate(positives),np.stack(negatives),np.concatenate(hits)
    return mix.proxy.fit(a,b,n)[1],mix.components(a,b,correct,n)


def rules(params,n):
    return params[f'joint_{n}'],params[f'match_{n}'],params[f'pooled_{n}'],params[f'split_{n}']


def all_claims(base,z,rule):
    joint,match,pooled,split=rule
    control=np.tanh(.5*(views.pairs(z)[1]@joint[:12]+joint[12]))
    x=paired(z,match)
    merged=x@pooled[:2]+pooled[2]
    mixture=np.logaddexp.reduce(mix.log_components(x,split),axis=2)
    return base[:,None,None]+np.stack((control,.5*merged,.5*mixture),axis=2)


def recompute(base,z,rule,pred):
    return np.column_stack((base,prior.lookup(all_claims(base,z,rule),pred)))


class Nested(pool.Pool):
    version=VERSION

    def fit_nomination(self):
        super().fit_nomination()
        n=len(self.x)
        self.params[f'pooled_{n}'],self.params[f'split_{n}']=calibration(self.gram)

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                a,b=f'pooled_{n}',f'split_{n}'
                if f[a].shape!=(3,) or not np.isfinite(f[a]).all():
                    raise ValueError('Invalid nested calibration')
                mix.log_components(np.zeros((1,2)),f[b])
                state.params.update({a:f[a],b:f[b]})
        return state


class Membership(pool.Membership):
    version,backend=VERSION,Nested
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4),space=SPACE)


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)
