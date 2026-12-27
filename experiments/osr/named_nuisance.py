"""Quality direction removal in the six support kernels, prior to candidate matching."""
from functools import cached_property
import numpy as np

from . import named_views as views,named_support as prior,partial_identity as partial,band_span as band
from .named_quality import DEPTH,SPACE,encode,extract,original

VERSION='osr-named-nuisance-1'
ARMS=(*prior.ARMS[:5],'linear_link','quality_project','quality_residual')
PRIMARY='quality_residual'


class Direction:
    """Two PSD maps: remove a direction, or subtract its quality-predicted component."""
    def __init__(self,K,t,k):
        if K.shape!=(6,len(t),len(t)) or len(t)%k or t.ndim!=1 or not np.isfinite(t).all():
            raise ValueError('Expected paired enrollment quality and six kernels')
        self.k=k
        centered=t.reshape(-1,k)
        change=(centered-centered.mean(1,keepdims=True)).ravel()
        self.norm=np.linalg.norm(change)
        self.h=change/self.norm if self.norm>1.e-10 else np.zeros_like(t)
        self.g=K@self.h
        self.length=np.maximum(self.g@self.h,0.)
        self.inv=np.divide(1.,self.length,out=np.zeros_like(self.length),where=self.length>1.e-12)
        self.range=t.min(),t.max(),t.mean()
        self.u=self.coefficient(t)
        self.gram,_=self.transform(K,K.diagonal(axis1=1,axis2=2),t)

    def coefficient(self,t):
        lo,hi,avg=self.range
        return (np.clip(t,lo,hi)-avg)/self.norm if self.norm>1.e-10 else np.zeros_like(t)

    def transform(self,cross,diag,t):
        if cross.shape!=(6,len(t),len(self.h)) or diag.shape!=cross.shape[:2] or not np.isfinite(t).all():
            raise ValueError('Unpaired query quality')
        q=cross@self.h
        u=self.coefficient(t)
        projected=cross-(q*self.inv[:,None])[:,:,None]*self.g[:,None,:]
        pnorm=diag-q*q*self.inv[:,None]
        adjusted=(cross-u[None,:,None]*self.g[:,None,:]-q[:,:,None]*self.u[None,None,:]
                  +self.length[:,None,None]*u[None,:,None]*self.u[None,None,:])
        anorm=diag-2.*u*q+self.length[:,None]*u**2
        return np.concatenate((projected,adjusted)),np.concatenate((pnorm,anorm))

    @cached_property
    def models(self):
        return band.fit(self.gram,self.k)

    def response(self,cross,diag,t):
        return partial.responses(self.models,*self.transform(cross,diag,t))


def calibration(K,t):
    n=K.shape[1]//5
    ix=np.arange(n*5).reshape(n,5)
    positive,negative=[],[]
    for f in range(5):
        probes=ix[:,f]
        train=np.delete(ix,f,axis=1)
        for i in range(n):
            keep=np.arange(n)!=i
            s=train[keep].ravel()
            base=K[:,s][:,:,s]
            cross,diag=K[:,probes][:,:,s],K[:,probes,probes]
            unchanged=partial.responses(band.fit(base,4),cross,diag)
            pick=unchanged[:,1].argmax(1)
            fields=Direction(base,t[s],4).response(cross,diag,t[probes])
            data=np.stack([views.pairs(v)[1][np.arange(n),pick] for v in np.split(fields,2,axis=1)],axis=1)
            positive.append(data[keep])
            negative.append(data[i])
    a,b=np.concatenate(positive),np.stack(negative)
    return [views.fit_views(a[:,j],b[:,j],n) for j in range(2)]


def rules(params,n):
    return params[f'joint_{n}'],params[f'quality_project_{n}'],params[f'quality_residual_{n}']


def all_claims(base,z,rule):
    if z.ndim!=3 or z.shape[1]!=19 or not np.isfinite(z).all() or not np.all(z[:,6]==z[:,6,:1]):
        raise ValueError('Invalid quality-conditioned candidate fields')
    fields=z[:,:6],z[:,7:13],z[:,13:]
    values=[views.pairs(v)[1]@w[:12]+w[12] for v,w in zip(fields,rule,strict=True)]
    return base[:,None,None]+.5*np.stack(values,axis=2)


def recompute(base,z,rule,pred):
    return np.column_stack((base,prior.lookup(all_claims(base,z,rule),pred)))


class Adjusted(views.Views):
    version,depth=VERSION,DEPTH
    kernel=staticmethod(original)

    @cached_property
    def direction(self):
        return Direction(self.gram,self.bank[:,-1,0].astype(float),5)

    def fit_nomination(self):
        super().fit_nomination()
        n=len(self.x)
        t=self.bank[:,-1,0].astype(float)
        self.params[f'levels_{n}']=np.r_[t.mean(),t.min(),t.max(),np.quantile(t,[.25,.5,.75])]
        self.params[f'quality_project_{n}'],self.params[f'quality_residual_{n}']=calibration(self.gram,t)

    def full(self,q):
        history,h,w=views.Offset.trace(self,q)
        cross,diag=self.kernel(q,self.bank)
        z=partial.responses(self.models,cross,diag)
        t=q[:,-1,0].astype(float)
        extra=self.direction.response(cross,diag,t)
        measured=np.broadcast_to(t[:,None,None],(len(q),1,len(self.x)))
        return self.combine(history,h,z),h,w,np.concatenate((z,measured,extra),axis=1)

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                for name,size in [('quality_project',14),('quality_residual',14),('levels',6)]:
                    key=f'{name}_{n}'
                    if f[key].shape!=(size,) or not np.isfinite(f[key]).all():
                        raise ValueError('Invalid kernel quality calibration')
                    state.params[key]=f[key]
        return state


class Membership(views.Membership):
    version,backend,space,depth=VERSION,Adjusted,SPACE,DEPTH
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4),space=SPACE)


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)
