"""Freeze the population model before adding devices, then predict in directions absent from old support."""
import numpy as np
from scipy.special import logsumexp
from . import two_scatter_verifier as scatter,packet_precision_verifier as robust
from . import joint_history_verifier as history
from .association_verifier import WIDTH,AUX,INPUT,encode,measure,combine
from .frozen_registration import RegisteredBank

VERSION="osr-population-before-arrival-c8-v1"
FIELDS=("conditional","new","relative","span","outer","increment","old")
METHODS=("conditional","paired","guarded","new","relative","span","outer","increment",
         "positive","all","admit","combined","raw","raw_new","raw_span","raw_outer")
PRIMARY="conditional"


def center_state(population,v):
    center,basis,models,_=population
    P=models[0][0]
    delta=v.mean(1)-center
    visible=delta@basis.T
    return visible@P,delta-visible@basis,v.shape[1]


def predict(population,state,x):
    center,basis,models,old_k=population
    P,old,lam,floor,outside=models[0]
    a=x-center
    z=a@basis.T
    q=z@P
    u=(a-z@basis)/np.sqrt(floor)
    other=(u*u).sum(1)
    size=u.shape[1]-q.shape[1]
    nu=old_k-1.
    def distances(q,m,variance,k):
        r,s,t=scatter.posterior(variance,k)
        mean=m*r
        neg=(q*q/t).sum(1)
        positive=((q*q/s).sum(1)[:,None]-2.*((q/s)@mean.T)+(mean*mean/s).sum(1)).clip(0.)
        return neg,positive,float(np.log(t/s).sum())
    def bands(M,tail,k):
        neg,match,ld=distances(q,M,lam,k)
        r,s,t=scatter.posterior(outside,k)
        u0=other/t
        u1=other[:,None]/s
        if tail is not None:
            mu=(r/np.sqrt(floor))*tail
            u1=(u1+((mu*mu).sum(1)-2.*(u@mu.T))/s).clip(0.)
        extra=size*np.log(t/s)
        full=robust.student(neg+u0,match+u1,ld+extra,len(center),nu)
        span=robust.student(neg,match,ld,len(basis),nu)
        outer=robust.student(u0,u1,extra,size,nu)
        return full,span,outer
    current=bands(*state)
    old_score=bands(old,None,old_k)[0]
    return current,logsumexp(old_score,axis=1)-np.log(len(old))


def pool(current,prior,n):
    full,span,outer=(logsumexp(z,axis=1)-np.log(z.shape[1]) for z in current)
    count=current[0].shape[1]
    mixed=np.logaddexp(full+np.log(count),prior+np.log(n))-np.log(n+count)
    return np.column_stack((full-np.logaddexp(0.,prior)+np.log(2.),full,
                            full-prior,span,outer,mixed-prior,prior))


def calibrate_batch(population,v,old):
    good,bad=[],[]
    for j in range(5):
        trial=center_state(population,np.delete(v,j,axis=1))
        all_names,prior=predict(population,trial,v[:,j])
        for i in range(len(v)):
            mask=np.arange(len(v))!=i
            score=pool(tuple(u[:,mask] for u in all_names),prior,old)
            good.append(score[mask])
            bad.append(score[i])
    pos,neg=np.concatenate(good),np.stack(bad)
    a,b=pos.mean(0),neg.mean(0)
    var=.5*(pos.var(0)+neg.var(0))
    scale=(a-b)/var.clip(1.e-10)
    return (.5*(a+b),scale),dict(known=a.tolist(),foreign=b.tolist(),slope=scale.tolist())


def calibrate(values,error):
    (base,states),info=robust.calibrate(values,error)
    batches,rows=[],[]
    for left,right in zip(states,states[1:]):
        old,population=left[:2]
        n=right[0]
        v=scatter.native(values[old:n])
        (mu,scale),stats=calibrate_batch(population,v,old)
        new=center_state(population,v)
        frac=(new[1]**2).sum(1)/((v.mean(1)-population[0])**2).sum(1).clip(1.e-12)
        batches.append((old,n,population,new,mu,scale))
        rows.append(dict(old=old,n=n,outside=population[2][0][-1],fraction=float(frac.mean()),**stats))
    return (base,states,batches),dict(population=rows,**info)


def scores(model,x,e):
    base,states,batches=model
    prior=history.scores(base,x,e)
    a=prior[:,:,history.METHODS.index("paired")]
    b=prior[:,:,history.METHODS.index("guarded")]
    extra=np.zeros((*a.shape,6))
    all_axes=np.empty_like(a)
    v=scatter.native(x)
    start=0
    for n,model,mu,scale in states:
        raw=robust.evaluate(model,v)[0][:,3]
        all_axes[:,start:n]=((raw-mu[3])*scale[3])[:,None]
        start=n
    for old,n,model,state,mu,scale in batches:
        t=pool(*predict(model,state,v),old)
        extra[:,old:n,:]=((t-mu)*scale)[:,None,:6]
    u,new,relative,span,outer,inc=np.moveaxis(extra,2,0)
    positive=np.maximum(0.,u)
    return np.stack((a+u,a,b,a+new,a+relative,a+span,a+outer,a+inc,a+positive,a+all_axes,
                     a+all_axes+positive,a+all_axes+u,u,new,span,outer),axis=2)


class Bank(RegisteredBank):
    version,methods,primary=VERSION,METHODS,PRIMARY
    input_shape,width,aux=INPUT,WIDTH,AUX
    measure=staticmethod(measure)
    calibrate=staticmethod(calibrate)
    scores=staticmethod(scores)
    combine=staticmethod(combine)
