"""Test inter-view agreement on the five supports after controlling for clock affinity."""
import numpy as np
from experiments.pamf_phase2_practical.io import require
from . import joint_history_verifier as history,protected_cohort_verifier as guard
from .association_verifier import WIDTH,AUX,INPUT,NATIVE,encode,measure,combine,unit,gallery
from .within_clock_verifier import clock_terms,within
from .frozen_registration import RegisteredBank,STAGES

VERSION="osr-conditional-alignment-c8-v1"
METHODS=("residual","paired","guarded","unadjusted","marginal","marginal_full","veto","admit",
         "latest","protected","with_guard","raw","raw_full","raw_marginal","raw_plain","raw_shared")
PRIMARY="residual"
I,J=np.triu_indices(5,k=1)


def pairs(z,affinity):
    a=z-z.mean(2,keepdims=True)
    b=affinity-affinity.mean(2,keepdims=True)
    length=(b*b).sum(2,keepdims=True)
    c=np.divide(b,np.sqrt(length),out=np.zeros_like(b),where=length>1.e-24)
    projection=c[:,:,:,None]*(a*c[:,:,:,None]).sum(2,keepdims=True)
    k=z.shape[2]
    def normalized(x,dof):
        dot=(x[:,:,:,I]*x[:,:,:,J]).sum((1,2))
        sq=(x*x).sum(2)
        variance=(sq[:,:,I]*sq[:,:,J]/dof).sum(1)
        return np.divide(dot,np.sqrt(variance),out=np.zeros_like(dot),where=variance>1.e-24)
    return normalized(a-projection,k-1-(length>1.e-24)),normalized(a,k-1)


def observe(state,x,e):
    mean,v,f,r,extra=state
    q=unit(x[:,:NATIVE].reshape(-1,8,320)-mean)
    sim=np.einsum("bwc,nkwc->bnkw",q,v,optimize=True)
    b=clock_terms(x,e,f,r,extra)[0]
    links=np.column_stack([within(sim[:,:,:,j],b) for j in range(8)])
    z=np.concatenate((sim[:,:,:,1:5],sim[:,:,:,5:].mean(3,keepdims=True)),axis=3)
    adjusted,plain=pairs(z,b)
    return np.column_stack((links,adjusted,plain))


def train(v,r):
    n=len(v)
    p,q=[],[]
    for slot in range(5):
        for j in range(n):
            keep=np.arange(n)!=j
            state=gallery(np.delete(v[keep],slot,axis=1),np.delete(r[keep],slot,axis=1))
            a=observe(state,v[:,slot],r[:,slot])
            p.append(a[keep])
            q.append(a[j])
    return np.concatenate(p),np.stack(q)


def coefficients(p,q,n):
    mean,other=p.mean(0),q.mean(0)
    d=mean-other
    S=.5*(np.cov(p.T)+np.cov(q.T))
    lam=8./(8.+n)
    cov=(1.-lam)*S+lam*np.diag(S.diagonal().clip(1.e-10))
    def fit(indices):
        w=np.zeros(28)
        w[indices]=np.linalg.solve(cov[np.ix_(indices,indices)],d[indices])
        return w
    a,b,c=np.arange(8),np.arange(8,18),np.arange(18,28)
    shared=fit(a)
    w=np.stack((fit(np.r_[a,b])-shared,fit(np.r_[a,c])-shared,fit(b),fit(c),shared),axis=1)
    require(np.isfinite(w).all(),"Invalid inter-view calibration")
    return (.5*(mean+other),w),dict(n=n,shrinkage=lam,separation=(d@w).tolist(),
           correlation=float(np.corrcoef((p@w)[:,0],(p@w)[:,1])[0,1]) if np.all((p@w)[:,:2].std(0)>1.e-10) else None,
           weights=w[8:18,0].tolist(),cross_norm=float(abs(cov[:8]@w[:,0]).max()))


def calibrate(values,error):
    base,info=history.calibrate(values,error)
    heads,logs=[],[]
    for n in STAGES:
        if n>len(values):
            break
        head,record=coefficients(*train(values[:n],error[:n]),n)
        heads.append(head)
        logs.append(record)
    return (base,heads),dict(alignment=logs,**info)


def scores(model,x,e):
    base,heads=model
    old=history.scores(base,x,e)
    paired=old[:,:,history.METHODS.index("paired")]
    protected=old[:,:,history.METHODS.index("guarded")]
    birth=np.empty((*paired.shape,5))
    low=np.zeros_like(paired)
    start=0
    for (n,ref,*_),(mu,w) in zip(base[0],heads,strict=True):
        z=(observe(ref,x,e)-mu)@w
        birth[:,start:n]=z[:,None]
        low[:,:start]=np.minimum(low[:,:start],z[:,:1])
        low[:,start:n]=z[:,:1]
        start=n
    r,a,b,c,d=np.moveaxis(birth,2,0)
    return np.stack((paired+r,paired,protected,paired+a,paired+b,paired+c,paired+np.minimum(r,0.),
                     paired+np.maximum(r,0.),paired+z[:,:1],paired+low,protected+r,r,a,b,c,d),axis=2)


class Bank(RegisteredBank):
    version,methods,primary=VERSION,METHODS,PRIMARY
    input_shape,width,aux=INPUT,WIDTH,AUX
    measure=staticmethod(measure)
    calibrate=staticmethod(calibrate)
    scores=staticmethod(scores)
    combine=staticmethod(combine)
