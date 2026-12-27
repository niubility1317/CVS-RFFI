"""Probe-to-device distance with a shared convex mixture of the six support views."""
from functools import cached_property
from itertools import combinations

import numpy as np

from . import named_views as views,named_support as prior,partial_identity as partial,band_span as band
from .cohort_offset import Offset
from .six_response import DEPTH,SPACE,encode,extract

VERSION='osr-named-hull-1'
ARMS=(*prior.ARMS[:5],'linear_link','hull_mean','hull_joint')
PRIMARY='hull_joint'


class Hull:
    """Exact active-face enumeration for a four- or five-point regularized hull."""
    def __init__(self,K,k):
        size=K.shape[-1]
        if k not in (4,5) or size%k or size<2*k or K.shape!=(6,size,size) or not np.isfinite(K).all():
            raise ValueError('Need six complete support kernels')
        self.k=k
        n=size//k
        ix=np.arange(n)
        blocks=K.reshape(6,n,k,n,k)[:,ix,:,ix,:].transpose(1,0,2,3)
        center=np.eye(k)-1./k
        centered=center@blocks@center
        variance=centered.trace(axis1=2,axis2=3).mean(1)/(k-1)
        self.scale=1./(6*np.maximum(variance,1.e-10))
        G=np.einsum('v,vnij->nij',self.scale,blocks)
        self.mu=G.mean(1)
        self.level=self.mu.mean(1)
        A=center@G@center+np.eye(k)/k
        self.faces=[]
        for count in range(1,k+1):
            for subset in combinations(range(k),count):
                j=np.array(subset)
                inverse=np.linalg.inv(A[:,j][:,:,j])
                row=inverse.sum(2)
                self.faces.append((j,inverse,row,row.sum(1)))

    def distances(self,cross,diag):
        if cross.shape!=(6,len(diag.T),self.mu.size) or diag.shape!=cross.shape[:2]:
            raise ValueError('Wrong probe Gram layout')
        v=np.einsum('v,vbi->bi',self.scale,cross).reshape(-1,*self.mu.shape)
        d=self.scale@diag
        mean=d[:,None]-2.*v.mean(2)+self.level
        b=v-self.mu
        b=b-b.mean(2,keepdims=True)
        best=mean.copy()
        for j,inverse,row,total in self.faces:
            x=b[:,:,j]
            shift=(1.-(x*row).sum(2))/total
            alpha=np.einsum('nij,bnj->bni',inverse,x)+shift[:,:,None]*row
            # On this face A alpha = x + shift * 1. The uniform penalty is zero.
            value=mean-1./self.k**2+shift-(alpha*x).sum(2)
            best=np.where((alpha>=-1.e-10).all(2),np.minimum(best,value),best)
        return np.maximum(np.stack((mean,best),axis=1),0.)

    def scores(self,cross,diag):
        d=self.distances(cross,diag)
        return (1.-d)/(1.+d)


def observations(z):
    if z.ndim!=3 or z.shape[1]!=8 or not np.isfinite(z).all():
        raise ValueError('Expected six responses plus uniform and convex compatibility')
    pair,x=views.pairs(z[:,:6])
    select=(z[:,:6].mean(1)[:,None,:]==pair[:,:,1:2])&~np.eye(z.shape[2],dtype=bool)
    weights=select/select.sum(2,keepdims=True)
    y=z[:,6:].transpose(0,2,1)
    return x,np.stack((y,weights@y),axis=3)


def hull_match(s,probes,bank,cross,diag):
    return Hull(bank,4).scores(cross,diag)


def calibration(K,match_fn=hull_match,*,fitter=views.fit_views):
    n=K.shape[1]//5
    ix=np.arange(n*5).reshape(n,5)
    positive,negative=[],[]
    for f in range(5):
        probes=ix[:,f]
        train=np.delete(ix,f,axis=1)
        for i in range(n):
            keep=np.arange(n)!=i
            s=train[keep].ravel()
            bank=K[:,s][:,:,s]
            cross,diag=K[:,probes][:,:,s],K[:,probes,probes]
            z=partial.responses(band.fit(bank,4),cross,diag)
            match=match_fn(s,probes,bank,cross,diag)
            x,y=observations(np.concatenate((z,match),axis=1))
            item=np.concatenate((x,y.reshape(n,n-1,4)),axis=2)[np.arange(n),z[:,1].argmax(1)]
            positive.append(item[keep])
            negative.append(item[i])
    a,b=np.concatenate(positive),np.stack(negative)
    return [fitter(a[:,j],b[:,j],n) for j in (np.arange(14),np.r_[:12,14:16])]


def rules(params,n):
    return params[f'joint_{n}'],params[f'hull_mean_{n}'],params[f'hull_joint_{n}']


def all_claims(base,z,rule):
    x,y=observations(z)
    blocks=[x,*[np.concatenate((x,y[:,:,j]),axis=2) for j in range(2)]]
    values=[v@w[:-2]+w[-2] for v,w in zip(blocks,rule,strict=True)]
    return base[:,None,None]+.5*np.stack(values,axis=2)


def recompute(base,z,rule,pred):
    return np.column_stack((base,prior.lookup(all_claims(base,z,rule),pred)))


class Joint(views.Views):
    version=VERSION

    @cached_property
    def hull(self):
        return Hull(self.gram,5)

    def fit_nomination(self):
        super().fit_nomination()
        n=len(self.x)
        self.params[f'hull_mean_{n}'],self.params[f'hull_joint_{n}']=calibration(self.gram)

    def full(self,q):
        history,h,w=Offset.trace(self,q)
        cross,diag=self.kernel(q,self.bank)
        z=partial.responses(self.models,cross,diag)
        match=self.hull.scores(cross,diag)
        return self.combine(history,h,z),h,w,np.concatenate((z,match),axis=1)

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                for name in ARMS[-2:]:
                    key=f'{name}_{n}'
                    if f[key].shape!=(16,) or not np.isfinite(f[key]).all():
                        raise ValueError('Invalid hull calibration')
                    state.params[key]=f[key]
        return state


class Membership(views.Membership):
    version,backend=VERSION,Joint
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4),space=SPACE)


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)
