"""Compare real within-device grouping with balanced, mixed-origin reference libraries."""
import numpy as np

from . import named_library as lib,named_support as prior,named_views as views
from .named_neighbor import DEPTH,SPACE,encode,extract

VERSION='osr-named-shuffle-1'
ARMS=(*prior.ARMS[:5],'linear_link','library_fit','group_gain')
PRIMARY='group_gain'
DRAWS=4


def assignments(n,k):
    """Each packet appears once. A pseudo-device contains k different original devices."""
    if n<k or k<2:
        raise ValueError('Too few devices for disjoint-origin pseudo classes')
    rng=np.random.default_rng([20261227,n,k])
    for _ in range(DRAWS):
        order=rng.permutation(n)
        shift=rng.choice(n,k,replace=False)
        shots=np.stack([rng.permutation(k) for _ in range(n)])
        owners=order[(np.arange(n)[:,None]+shift[None])%n]
        yield (k*owners+shots[owners,np.arange(k)]).ravel()


class Shuffled:
    def __init__(self,kernels,k):
        self.true=lib.Library(kernels,k)
        self.references=[(s,lib.Library(kernels[:,s][:,:,s],k))
                         for s in assignments(kernels.shape[1]//k,k)]

    def fields(self,cross):
        original=self.true.fields(cross)
        scores,gaps=[],[]
        for order,model in self.references:
            _,d,_,gap=model.distances(cross[:,:,order])
            scores.append(1./(1.+d))
            gaps.append(gap)
        tail=np.column_stack((np.mean(scores,axis=0),np.std(scores,axis=0),np.max(gaps,axis=0)))
        return np.concatenate((original,np.broadcast_to(tail[:,:,None],
                               (len(original),3,original.shape[2]))),axis=1)


def observations(z):
    if z.ndim!=3 or z.shape[1]!=13 or not np.isfinite(z).all():
        raise ValueError('Expected true and mixed-origin fits')
    x=views.pairs(z[:,:6])[1]
    true=z[:,7,0]
    return x,np.column_stack((true,true-z[:,10,0]))


def rules(params,n):
    return params[f'joint_{n}'],params[f'library_fit_{n}'],params[f'group_gain_{n}']


def all_claims(base,z,rule):
    return lib.all_claims(base,z,rule,observations)


def recompute(base,z,rule,pred):
    return np.column_stack((base,prior.lookup(all_claims(base,z,rule),pred)))


class Contrast(lib.Joint):
    version=VERSION
    estimator=Shuffled
    describe=staticmethod(observations)
    extra_names=ARMS[-2:]


class Membership(views.Membership):
    version,backend,space,depth=VERSION,Contrast,SPACE,DEPTH
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4),space=SPACE)


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)
