"""Control for old-gallery affinity when testing the arrival of a particular cohort."""
import numpy as np
from scipy.special import logsumexp
from experiments.pamf_phase2_practical.io import require
from . import joint_history_verifier as history,cross_view_verifier as views
from .association_verifier import WIDTH,AUX,INPUT,encode,measure,combine
from .frozen_registration import RegisteredBank,STAGES

VERSION="osr-entry-control-c8-v1"
METHODS=("conditional","paired","guarded","new","change","uniform","individual","mean",
         "veto","admit","with_guard","raw","raw_new","raw_change","raw_omit","raw_gain")
PRIMARY="conditional"


def reference(old,add):
    # A held-out new transmitter is absent even from the variance and rank estimates.
    return [(np.concatenate((centers,v.mean(1))),scale,rank)
            for (centers,scale,rank),v in zip(views.fit(old),views.groups(add),strict=True)]


def evidence(state,x,b):
    values=views.likelihood(state,x)[0][:,1:]
    baseline=logsumexp(values[:,:,:b],axis=2)-np.log(b)
    new=values[:,:,b:]
    m=new.shape[2]
    # Compute all m equal-size changes, one for each complete device omission.
    out=np.stack([logsumexp(np.delete(new,j,axis=2),axis=2) for j in range(m)],axis=1)-np.log(m-1.)
    inside=(out.sum(1,keepdims=True)-out)/(m-1.)
    old=np.broadcast_to(baseline[:,None],inside.shape)
    return np.concatenate((old,inside),axis=2),np.concatenate((old,out),axis=2)


def episode(x,b,n):
    refs,positive,negative=[],[],[]
    for slot in range(5):
        keep=np.delete(x[:n],slot,axis=1)
        g=reference(keep[:b],keep[b:])
        p,q=evidence(g,x[b:n,slot],b)
        idx=np.arange(n-b)
        positive.append(p[idx,idx])
        negative.append(q[idx,idx])
        refs.append(g)
    return refs,(np.concatenate(positive),np.concatenate(negative))


def learn(trials):
    p,q=[np.concatenate(parts) for parts in zip(*trials,strict=True)]
    require(np.array_equal(p[:,:5],q[:,:5]),"Unpaired enrollment probes")
    d=p.mean(0)-q.mean(0)
    cov=.5*(np.cov(p.T)+np.cov(q.T))
    lam=10./(10.+len(q)/5.)
    V=(1.-lam)*cov+lam*np.diag(cov.diagonal().clip(1.e-8))
    def projected(a):
        return a.T@np.linalg.solve(a@V@a.T,a@d)
    eye=np.eye(10)
    change=eye[5:]-eye[:5]
    w=np.stack((np.linalg.solve(V,d),projected(eye[5:]),projected(change),
                projected(change.mean(0,keepdims=True))),axis=1)
    require(np.isfinite(w).all(),"Invalid cohort projection")
    return (.5*(p.mean(0)+q.mean(0)),w),dict(support=len(q),shrinkage=lam,paired_gap=d.tolist(),
            separation=(d@w).tolist(),weight=w[:,0].tolist())


def apply(head,t):
    mu,w=head
    return (t-mu)@w


def calibrate(values,error):
    base,info=history.calibrate(values,error)
    stages,trials,log=[],[],[]
    for b,n in zip(STAGES,STAGES[1:]):
        if n>len(values):
            break
        refs,block=episode(values,b,n)
        previous=None
        if stages:
            g,h=[apply(stages[-1][3],v) for v in block]
            previous=dict(present=g.mean(0).tolist(),absent=h.mean(0).tolist(),
                          win=((g>h).mean(0)+.5*(g==h).mean(0)).tolist())
        trials.append(block)
        head,stats=learn(trials)
        stages.append((b,n,refs,head,learn([block])[0]))
        log.append(dict(n=n,previous=previous,**stats))
    return (base,stages),dict(entry=log,**info)


def scores(model,x,e):
    base,stages=model
    raw=history.scores(base,x,e)
    paired=raw[:,:,history.METHODS.index("paired")]
    old=raw[:,:,history.METHODS.index("guarded")]
    extra=np.zeros((*old.shape,7))
    for b,n,refs,head,solo in stages:
        p,q=[np.mean(v,axis=0) for v in zip(*(evidence(ref,x,b) for ref in refs),strict=True)]
        a=apply(head,p)
        extra[:,b:n,:4]=a
        extra[:,b:n,4]=apply(solo,p)[:,:,0]
        extra[:,b:n,5]=a[:,:,0].mean(1,keepdims=True)
        extra[:,b:n,6]=apply(head,q)[:,:,0]
    z,n,d,u,i,m,r=np.moveaxis(extra,2,0)
    return np.stack((paired+z,paired,old,paired+n,paired+d,paired+u,paired+i,paired+m,
                     paired+np.minimum(z,0.),paired+np.maximum(z,0.),old+z,z,n,d,r,z-r),axis=2)


class Bank(RegisteredBank):
    version,methods,primary=VERSION,METHODS,PRIMARY
    input_shape,width,aux=INPUT,WIDTH,AUX
    measure=staticmethod(measure)
    calibrate=staticmethod(calibrate)
    scores=staticmethod(scores)
    combine=staticmethod(combine)
