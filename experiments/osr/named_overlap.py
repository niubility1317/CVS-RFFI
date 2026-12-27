"""Reconstruct support-mean matches and remove the part of a rival explained by the claim."""
import numpy as np

from . import named_proxy as proxy,named_support as prior,partial_identity as partial,band_span as band
from .named_support import DEPTH,SPACE,encode,extract,cached_replay

VERSION='osr-named-overlap-1'
ARMS=(*prior.ARMS[:5],'proxy_pair','mean_pair','residual_pair')
PRIMARY='residual_pair'


def geometry(models,K,k):
    """Compute the per-class noise of an empirical kernel mean in the fitted metric."""
    n=K.shape[1]//k
    shapes=[]
    for model,a in zip(models,K,strict=True):
        G=a-model.mean-model.mean[:,None]+model.level
        B=G-G@model.L@G
        C=B.reshape(n,k,n,k).mean((1,3))
        mean_var=np.maximum((B.diagonal().reshape(n,k).mean(1)-C.diagonal())/(k-1),0.)
        # The pooled variance is the existing ridge. Replace it with each device's own variance.
        scale=np.sqrt(np.maximum(C.diagonal()+mean_var,1.e-10))
        corr=C/np.outer(scale,scale)
        shapes.append(np.stack((model.normal,model.solve,np.diag(scale),corr)))
    return np.stack(shapes)


def mean_match(s,shape):
    """Invert partial correlations without needing any stored query features."""
    normal,precision,diag,corr=shape
    if not np.isfinite(s).all() or (np.abs(s)>=1.).any():
        raise ValueError('Degenerate partial response')
    a=s*np.sqrt(precision.diagonal()/(1.-s*s))
    v=a@normal
    length=np.sqrt(1.+(a*v).sum(1))
    return v/(length[:,None]*diag.diagonal())


def features(z,shapes):
    # Match the same physical rival across both kernels before maximizing.
    t=np.stack([mean_match(s,shape) for s,shape in zip(z.transpose(1,0,2),shapes,strict=True)])
    v=t.mean(0)
    r=shapes[:,3]
    residual=sum((q[:,None,:]-c*q[:,:,None])/np.sqrt(np.maximum(1.-c*c,1.e-12))
                 for q,c in zip(t,r,strict=True))/len(t)
    ix=np.arange(v.shape[1])
    residual[:,ix,ix]=-np.inf
    return np.stack((v,proxy.rivals(v),residual.max(2)),axis=2)


def calibrate(K):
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
            models=band.fit(bank,4)
            z=partial.responses(models,K[:,probes][:,:,s],K[:,probes,probes])
            pick=z[:,1].argmax(1)
            obs=features(z,geometry(models,bank,4))[np.arange(n),pick]
            positive.append(obs[keep])
            negative.append(obs[i])
    a,b=np.concatenate(positive),np.stack(negative)
    return np.stack([proxy.fit(a[:,[0,j]],b[:,[0,j]],n)[1] for j in (1,2)])


def rules(params,n):
    return proxy.rules(params,n),params[f'geometry_{n}'],params[f'pair_{n}']


def all_claims(base,z,rule):
    old,shapes,model=rule
    control=proxy.all_claims(base,z,old)[:,:,2]
    x=features(z,shapes)
    llr=x[:,:,:1]*model[:,0]+x[:,:,1:]*model[:,1]+model[:,2]
    return np.concatenate((control[:,:,None],base[:,None,None]+np.tanh(.5*llr)),axis=2)


def recompute(base,z,rule,pred):
    return np.column_stack((base,prior.lookup(all_claims(base,z,rule),pred)))


class Overlap(proxy.Proxy):
    version=VERSION

    def fit_nomination(self):
        super().fit_nomination()
        n=len(self.x)
        self.params[f'geometry_{n}']=geometry(self.models,self.gram,5)
        self.params[f'pair_{n}']=calibrate(self.gram)

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                for prefix,shape in [('geometry',(2,4,n,n)),('pair',(2,3))]:
                    key=f'{prefix}_{n}'
                    v=f[key]
                    if v.shape!=shape or not np.isfinite(v).all():
                        raise ValueError('Invalid overlap state')
                    state.params[key]=v
        return state


class Membership(proxy.Membership):
    version,backend=VERSION,Overlap
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4))


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)
