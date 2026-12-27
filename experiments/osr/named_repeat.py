"""Off-packet agreement across two registration kernels under balanced random assignments."""
from functools import cached_property
import numpy as np

from . import named_library as lib,named_support as prior,named_views as views,named_neighbor as near
from .named_neighbor import DEPTH,SPACE,encode,extract

VERSION='osr-named-repeat-1'
ARMS=(*prior.ARMS[:5],'linear_link','within_pair','repeat_pair')
PRIMARY='repeat_pair'


def moments(a,b,k):
    """Exact conditional mean and variance of distinct-packet agreement for centered rows."""
    m=a.shape[1]
    if a.shape!=b.shape or k<2 or m%k or m<2*k:
        raise ValueError('Expected balanced multi-packet enrollment')
    p=(k-1.)/(m-1)
    shared=p*(k-2.)/(m-2)
    disjoint=p*((k-2)*(k-3)+(m-k)*(k-1))/((m-2)*(m-3))
    dot=(a*b).sum(1)
    norm=(a*a).sum(1)*(b*b).sum(1)
    q=(a*a*b*b).sum(1)
    same=norm+dot*dot-2.*q
    touch=4.*q-2.*same
    apart=dot*dot-same-touch
    variance=p*(1.-p)*same+(shared-p*p)*touch+(disjoint-p*p)*apart
    group=lambda v:v.reshape(len(v),m//k,k).sum(2)
    actual=(group(a)*group(b)).sum(1)-dot
    return actual,-p*dot,np.maximum(variance,0.)


def center_unit(x):
    y=x-x.mean(1,keepdims=True)
    norm=np.linalg.norm(y,axis=1,keepdims=True)
    return np.divide(y,norm,out=np.zeros_like(y),where=norm>1.e-12)


class Repeat:
    def __init__(self,kernels,k):
        size=kernels.shape[-1]
        if kernels.shape!=(8,size,size) or size%k or size<2*k or not np.isfinite(kernels).all():
            raise ValueError('Expected raw plus seven native support kernels')
        self.offset=kernels.mean(1)
        self.k=k

    def fields(self,cross):
        x=cross-self.offset[:,None,:]
        a,b=center_unit(x[0]),center_unit(x[1:].mean(0))
        current=(a*b).sum(1)
        value,mean,var=moments(a,b,self.k)
        sd=np.sqrt(var*(a.shape[1]-1))
        adjusted=np.divide(value-mean,sd,out=np.zeros_like(value),where=sd>1.e-12)
        data=np.stack((current,adjusted,value,mean,var),axis=1)
        return np.broadcast_to(data[:,:,None],(*data.shape,a.shape[1]//self.k))


def observations(z):
    if z.ndim!=3 or z.shape[1]!=11 or not np.isfinite(z).all():
        raise ValueError('Expected same- and distinct-packet agreement')
    return views.pairs(z[:,:6])[1],z[:,6:8,0]


def rules(params,n):
    return params[f'joint_{n}'],params[f'within_pair_{n}'],params[f'repeat_pair_{n}']


def all_claims(base,z,rule):
    return lib.all_claims(base,z,rule,observations)


def recompute(base,z,rule,pred):
    return np.column_stack((base,prior.lookup(all_claims(base,z,rule),pred)))


class Cross(lib.Joint):
    version=VERSION
    estimator=Repeat
    describe=staticmethod(observations)
    extra_names=ARMS[-2:]

    @cached_property
    def native(self):
        return near.channels(self.bank,self.bank)

    def full(self,q):
        s,h,w,z=views.Views.full(self,q)
        extra=self.library.fields(near.channels(q,self.bank))
        return s,h,w,np.concatenate((z,extra),axis=1)


class Membership(views.Membership):
    version,backend,space,depth=VERSION,Cross,SPACE,DEPTH
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4),space=SPACE)


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)
