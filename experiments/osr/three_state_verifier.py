"""Estimate the three nomination outcomes from enrollment-only kernel episodes."""
import numpy as np
from experiments.pamf_phase2_practical.io import require
from . import anchor_verifier as base,nomination_verifier as selection
from .alternative_verifier import protect

SPACE="osr-three-state-v1"
DIM=5
MODES=("uniform","direct","mixture","merged","hit_only","miss_only","right_given_known",
       "balanced","linear","diagonal","score_only","cohort_only","top","flat",
       "miss_guard","mixture_guard","vote_guard")
RULES=tuple(action+"_"+key for action in base.POLICIES for key in MODES)
ARMS=base.REFERENCE+MODES+RULES
PRIMARY="birth_mixture"


def features(z):
    """For each possible claim: own level and disagreement, alternative mean, RMS, peak."""
    require(z.ndim==3 and z.shape[1]==6 and z.shape[2]>1 and np.isfinite(z).all(),"Wrong response table")
    d=z.mean(1)
    n=d.shape[1]
    avg=(d.sum(1,keepdims=True)-d)/(n-1.)
    rms=np.sqrt(np.maximum(0.,((d*d).sum(1,keepdims=True)-d*d)/(n-1.)))
    peak=np.where(np.eye(n,dtype=bool),-np.inf,d[:,None,:]).max(-1)
    return np.stack((d,z.std(1),avg,rms,peak),axis=-1)


def vote(x):
    first=x==x.max(-1,keepdims=True)
    return first/first.sum(-1,keepdims=True)


def episode(z,keep,absent):
    """Known probes are all current devices except one. Foreign trial uses the excluded one."""
    n=len(z)
    m=n-1
    require(z.shape==(n,6,m) and np.array_equal(keep,np.arange(n)!=absent),"Wrong omitted identity")
    raw=np.stack((vote(z).mean(1),vote(z.mean(1)),np.full((n,m),1./m)))
    # One pseudo-device with a uniform nomination keeps all three classes represented.
    w=(n*raw+1./m)/(n+1.)
    hit=np.zeros((n,m))
    hit[keep]=np.eye(m)
    miss=keep[:,None]-hit
    unknown=np.broadcast_to((~keep)[:,None],hit.shape)
    roles=np.stack((hit/m,miss/m,unknown))
    return features(z).reshape(-1,DIM),(w[:,None]*roles[None]).reshape(3,3,-1)


def populations(x,w,alpha):
    mass=w.sum(2)
    require(x.shape==(w.shape[-1],DIM) and (mass>0).all() and (w>=0).all(),"Missing trial outcome")
    weights=w/mass[...,None]
    mu=weights@x
    centered=x-mu[:,:,None]
    cov=(centered.swapaxes(-1,-2)*weights[:,:,None,:])@centered
    target=cov.mean(1,keepdims=True)*np.eye(DIM)
    regular=(1.-alpha)*cov+alpha*target+np.eye(DIM)*1.e-10
    prior=mass[:,0]/(mass[:,0]+mass[:,1])
    return prior,mu,regular


def calibrate(K,old):
    n=K.shape[1]//5
    folds=[(z,None,c,keep,i) for z,_,c,keep,i in base.support_folds(K,old)]
    prior_info,info=selection.fit_directions(*selection.collect(folds))
    controls=prior_info[:,[selection.MODES.index(k) for k in ("uniform","direct")]]
    observations,weights=zip(*(episode(z,keep,i) for z,_,_,keep,i in folds),strict=True)
    x=np.concatenate(observations)
    w=np.concatenate(weights,axis=-1)
    alpha=DIM/(DIM+n)
    prior,mu,cov=populations(x,w,alpha)
    # Preserve the voting prior for the uniform-density contrast; only the training weights change.
    pars=np.r_[prior,alpha,mu.ravel(),cov.ravel()].reshape(-1,2)
    return np.vstack((controls,pars)),dict(trials=info["trials"],prior=prior.tolist(),
          shrinkage=alpha,role_mean=mu.tolist(),role_sd=np.sqrt(cov.diagonal(axis1=-2,axis2=-1)).tolist())


def unpack(cut):
    par=cut[8:].ravel()
    return par[:3],par[4:4+9*DIM].reshape(3,3,DIM),par[4+9*DIM:].reshape(3,3,DIM,DIM)


def densities(x,mu,cov):
    diff=x[...,None,:]-mu
    sign,det=np.linalg.slogdet(cov)
    require((sign>0).all(),"Invalid covariance")
    return -.5*(det+np.einsum("...ki,kij,...kj->...k",diff,np.linalg.inv(cov),diff))


def combine(logp,p):
    a=logp[...,0]-logp[...,2]
    b=logp[...,1]-logp[...,2]
    return np.logaddexp(a+np.log(p),b+np.log1p(-p)),a,b


def posterior(logp,p):
    """Equal prior odds of enrolled vs foreign. Last axis: correct, mistaken, foreign."""
    terms=logp+np.array([np.log(p),np.log1p(-p),0.])
    return np.exp(terms-np.logaddexp.reduce(terms,axis=-1,keepdims=True))


def collapsed(x,mu,cov,p):
    center=p*mu[0]+(1.-p)*mu[1]
    gap=mu[0]-mu[1]
    within=p*cov[0]+(1.-p)*cov[1]+p*(1.-p)*np.outer(gap,gap)
    t=densities(x,np.stack((center,mu[2])),np.stack((within,cov[2])))
    return t[...,0]-t[...,1]


class Bank(base.Bank):
    version=SPACE
    use_precision=False
    shape=(8+(4+9*DIM*(DIM+1))//2,2)
    rules=RULES
    fit=staticmethod(calibrate)

    @staticmethod
    def evidence(z,p,old,cut):
        controls=selection.Bank.evidence(z,p,old,cut[:8])
        rates,means,covs=unpack(cut)
        rate,mu,cov=rates[0],means[0],covs[0]
        x=features(z)
        logp=densities(x,mu,cov)
        both,a,b=combine(logp,rate)
        single=collapsed(x,mu,cov,rate)
        right=a-b+np.log(rate/(1.-rate))
        equal=combine(logp,.5)[0]
        linear=combine(densities(x,mu,np.broadcast_to(cov.mean(0),cov.shape)),rate)[0]
        diagonal=combine(densities(x,mu,cov*np.eye(DIM)),rate)[0]
        own=combine(densities(x[...,:1],mu[:,:1],cov[:,:1,:1]),rate)[0]
        rest=combine(densities(x[...,2:],mu[:,2:],cov[:,2:,2:]),rate)[0]
        top=combine(densities(x,means[1],covs[1]),rates[1])[0]
        flat=combine(densities(x,means[2],covs[2]),rate)[0]
        u=controls[...,0]
        extra=np.stack((both,single,a,b,right,equal,linear,diagonal,own,rest,top,flat,
                        protect(u,b),protect(u,both),protect(u,b+np.log1p(-rate))),axis=-1)
        require(np.isfinite(extra).all(),"Invalid posterior scores")
        return np.concatenate((controls,extra),axis=-1)

    def verify(self,name,frames,*,space,arm=PRIMARY):
        return super().verify(name,frames,space=space,arm=arm)
