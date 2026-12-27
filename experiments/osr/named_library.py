"""Distance to the complete R88 native prototype hull without trusting a top-one name."""
from functools import cached_property
import numpy as np
from scipy.linalg import solve

from . import named_views as views,named_neighbor as near,named_support as prior
from . import partial_identity as partial,band_span as band
from .cohort_offset import Offset
from .named_neighbor import DEPTH,SPACE,encode,extract

VERSION='osr-named-library-1'
ARMS=(*prior.ARMS[:5],'linear_link','nearest_fit','library_fit')
PRIMARY='library_fit'


def simplex(x):
    ordered=np.sort(x,axis=1)[:,::-1]
    shift=(np.cumsum(ordered,axis=1)-1.)/np.arange(1,x.shape[1]+1)
    return np.maximum(x-shift.max(1,keepdims=True),0.)


class Library:
    """Shared within-TX metric and regularized label coordinates of the R88 native branch."""
    def __init__(self,kernels,k):
        self.w=near.weights(kernels,k)
        G=np.tensordot(self.w,kernels,axes=1)
        size=len(G)
        n=size//k
        Y=np.repeat(np.eye(n),k,axis=0)
        I=np.eye(size)
        M=Y/k
        E=I-Y@M.T
        S=E@G@E
        scale=S.trace()/(size-n)
        if not scale>1.e-12:
            raise ValueError('Expected variation within support devices')
        self.remove=E@solve(S+scale*I,E,assume_a='pos')
        self.project=I-self.remove@G
        B=G@self.project
        K=.5*(B+B.T)
        self.ridge=np.sqrt(2.)*solve(K+.1*I,Y,assume_a='pos')
        self.means=M
        self.labels=M.T@K@self.ridge
        self.centers=M.T@K@M+self.labels@self.labels.T
        H=np.eye(n)-1./n
        self.lipschitz=max(np.linalg.eigvalsh(H@self.centers@H)[-1],1.e-12)

    def coordinates(self,cross):
        if cross.ndim!=3 or cross.shape[0]!=7 or cross.shape[2]!=len(self.project) or not np.isfinite(cross).all():
            raise ValueError('Expected aligned native similarities')
        q=np.tensordot(self.w,cross,axes=1)
        white=q@self.project
        z=white@self.ridge
        norm=1.-((q@self.remove)*q).sum(1)+(z*z).sum(1)
        products=white@self.means+z@self.labels.T
        return norm,products

    def distances(self,cross):
        norm,products=self.coordinates(cross)
        sq=norm[:,None]+self.centers.diagonal()-2.*products
        a=np.eye(sq.shape[1])[sq.argmin(1)]
        # Fixed iterations and row-wise projection: neither speed nor results use other probes.
        for _ in range(96):
            gradient=a@self.centers-products
            gradient-=gradient.mean(1,keepdims=True)
            a=simplex(a-gradient/self.lipschitz)
        g=a@self.centers-products
        dual=2.*((g*a).sum(1)-g.min(1))
        residual=norm+((g-products)*a).sum(1)
        return np.maximum(sq,0.),np.maximum(residual,0.),a,np.maximum(dual,0.)

    def fields(self,cross):
        sq,residual,a,gap=self.distances(cross)
        repeat=lambda v:np.broadcast_to(v[:,None],a.shape)
        return np.stack((1./(1.+sq),repeat(1./(1.+residual)),a,repeat(gap)),axis=1)


def observations(z):
    if z.ndim!=3 or z.shape[1]!=10 or not np.isfinite(z).all():
        raise ValueError('Expected the six views and whole-library fit')
    return views.pairs(z[:,:6])[1],z[:,6:8].max(2)


def calibration(K,native,estimator=Library,describe=observations):
    n=K.shape[1]//5
    ix=np.arange(n*5).reshape(n,5)
    positive,negative=[],[]
    for f in range(5):
        probes=ix[:,f]
        train=np.delete(ix,f,axis=1)
        for i in range(n):
            keep=np.arange(n)!=i
            s=train[keep].ravel()
            z=partial.responses(band.fit(K[:,s][:,:,s],4),K[:,probes][:,:,s],K[:,probes,probes])
            lib=estimator(native[:,s][:,:,s],4)
            x,y=describe(np.concatenate((z,lib.fields(native[:,probes][:,:,s])),axis=1))
            obs=np.column_stack((x[np.arange(n),z[:,1].argmax(1)],y))
            positive.append(obs[keep])
            negative.append(obs[i])
    a,b=np.concatenate(positive),np.stack(negative)
    return [views.fit_views(a[:,j],b[:,j],n) for j in (np.arange(13),np.r_[:12,13])]


def rules(params,n):
    return params[f'joint_{n}'],params[f'nearest_fit_{n}'],params[f'library_fit_{n}']


def all_claims(base,z,rule,describe=observations):
    x,fit=describe(z)
    linear=rule[0]
    values=[x@linear[:12]+linear[12]]
    for j,model in enumerate(rule[1:]):
        values.append(x@model[:12]+fit[:,j,None]*model[12]+model[13])
    return base[:,None,None]+.5*np.stack(values,axis=2)


def recompute(base,z,rule,pred):
    return np.column_stack((base,prior.lookup(all_claims(base,z,rule),pred)))


class Joint(views.Views):
    version,depth=VERSION,DEPTH
    kernel=staticmethod(near.original)
    estimator=Library
    describe=staticmethod(observations)
    extra_names=ARMS[-2:]

    @cached_property
    def native(self):
        return near.channels(self.bank,self.bank)[1:]

    @cached_property
    def library(self):
        return self.estimator(self.native,5)

    def fit_nomination(self):
        super().fit_nomination()
        n=len(self.x)
        models=calibration(self.gram,self.native,self.estimator,self.describe)
        for name,model in zip(self.extra_names,models,strict=True):
            self.params[f'{name}_{n}']=model

    def full(self,q):
        history,h,w=Offset.trace(self,q)
        z=partial.responses(self.models,*self.kernel(q,self.bank))
        extra=self.library.fields(near.channels(q,self.bank)[1:])
        return self.combine(history,h,z),h,w,np.concatenate((z,extra),axis=1)

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                for name in cls.extra_names:
                    key=f'{name}_{n}'
                    if f[key].shape!=(15,) or not np.isfinite(f[key]).all():
                        raise ValueError('Invalid library calibration')
                    state.params[key]=f[key]
        return state


class Membership(views.Membership):
    version,backend,space,depth=VERSION,Joint,SPACE,DEPTH
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4),space=SPACE)


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)
