"""Estimate leave-view evidence with identical nomination rules on both enrollment groups."""
import numpy as np
from scipy.special import logsumexp
from experiments.pamf_phase2_practical.io import require
from . import protected_cohort_verifier as guard,cross_view_verifier as views
from .association_verifier import WIDTH,AUX,INPUT,encode,measure,combine,gallery
from .frozen_registration import RegisteredBank,STAGES

VERSION="osr-matched-view-conditional-c8-v1"
METHODS=("conditioned","guarded","marginal","joint","shared","privileged","full_choice","veto",
         "admit","latest","protected","raw","raw_marginal","raw_privileged","raw_joint","raw_shared")
PRIMARY="conditioned"


def select(ell):
    # Select using only the other views. The resulting index is never used as the OSR output name.
    other=ell.sum(1,keepdims=True)-ell
    k=other.argmax(2)
    all_views=ell.mean(1)
    winner=np.broadcast_to(all_views.argmax(1)[:,None],k.shape)
    deviation=ell-logsumexp(ell,axis=2,keepdims=True)+np.log(ell.shape[2])
    def take(indices):
        return np.take_along_axis(deviation,indices[:,:,None],axis=2)[:,:,0]
    absolute=logsumexp(all_views,axis=1)-np.log(ell.shape[2])
    concentration=all_views.max(1)-absolute
    return np.column_stack((absolute,concentration)),take(k),take(winner),deviation


def readout(state,x,e):
    gallery_view,alignment=state
    ell=views.likelihood(gallery_view,x)[0][:,1:]
    c,t,full,z=select(ell)
    shared=guard.evaluate(alignment,x,e)[:,-1]
    return np.column_stack((c,shared,t,full)),z


def episode(x,e,b,n):
    models,positive,negative,truth=[],[],[],[]
    for j in range(5):
        train=np.delete(x[:b],j,axis=1)
        state=(views.fit(train),gallery(train,np.delete(e[:b],j,axis=1)))
        out,z=readout(state,x[:n,j],e[:n,j])
        positive.append(out[:b])
        negative.append(out[b:])
        truth.append(z[np.arange(b),:,np.arange(b)])
        models.append(state)
    pos=np.concatenate(positive)
    neg=np.concatenate(negative)
    mu,sd=pos.mean(0),pos.std(0,ddof=1).clip(1.e-6)
    alternative=pos.copy()
    alternative[:,3:8]=np.concatenate(truth)
    return (models,mu,sd),((pos-mu)/sd,(neg-mu)/sd,(alternative-mu)/sd)


def estimate(trials,*,privileged=False,full=False):
    first=2 if privileged else 0
    ids=[0,1,2]+list(range(8,13) if full else range(3,8))
    positive=np.concatenate([r[first][:,ids] for r in trials])
    negative=np.concatenate([r[1][:,ids] for r in trials])
    prior=np.concatenate([np.full(len(p),len(n)/len(p)) for p,n,_ in trials])
    a,b=np.average(positive,weights=prior,axis=0),negative.mean(0)
    P=positive-a
    Q=negative-b
    S=.5*((P.T*prior)@P/prior.sum()+Q.T@Q/len(Q))
    lam=8./(8.+len(Q)/5.)
    V=(1.-lam)*S+lam*np.diag(S.diagonal().clip(1.e-8))
    d=a-b
    shared=np.r_[np.linalg.solve(V[:3,:3],d[:3]),np.zeros(5)]
    marginal=np.r_[np.zeros(3),np.linalg.solve(V[3:,3:],d[3:])]
    joint=np.linalg.solve(V,d)
    w=np.stack((joint-shared,marginal,joint,shared),axis=1)
    require(np.isfinite(w).all(),"Invalid projection")
    return (.5*(a+b),w),dict(shrinkage=lam,separation=(d@w).tolist(),
              weight=np.linalg.norm(w,axis=0).tolist(),negative=b.tolist(),positive=a.tolist())


def evaluate(head,z):
    normal,privileged,full=head
    def calc(coeff,values):
        center,w=coeff
        return (values-center)@w
    t=z[:,:8]
    left=calc(normal,t)
    oracle=calc(privileged,t)
    all_v=calc(full,np.column_stack((z[:,:3],z[:,8:])))
    return np.column_stack((left,oracle[:,0],all_v[:,0]))


def calibrate(values,error):
    states,base=guard.calibrate(values,error)
    models,trials,heads,history=[],[],[],[]
    for b in STAGES:
        if b>len(values):
            break
        n=min(len(values),STAGES[min(3,STAGES.index(b)+1)])
        ref,block=episode(values,error,b,n)
        models.append(ref)
        if n==b:
            break
        check=None
        if heads:
            check=dict(known=evaluate(heads[-1],block[0]).mean(0).tolist(),
                       foreign=evaluate(heads[-1],block[1]).mean(0).tolist())
        trials.append(block)
        matched,stats=estimate(trials)
        oracle,other=estimate(trials,privileged=True)
        full,all_views=estimate(trials,full=True)
        heads.append((matched,oracle,full))
        history.append(dict(n=n,old=b,matched=stats,privileged=other,full=all_views,
                        selection=float((block[2][:,3:8]-block[0][:,3:8]).mean()),before=check))
    return (states,models,heads),dict(stages=base["stages"],history=history)


def scores(model,x,e):
    states,refs,heads=model
    g=guard.scores(states,x,e)[:,:,0]
    n=states[-1][0]
    add=np.zeros((len(x),n,6))
    live=np.zeros_like(g)
    low=np.zeros_like(g)
    old=6
    for (stop,*_),(folds,mu,sd),head in zip(states[1:],refs[1:],heads,strict=True):
        t=sum(readout(f,x,e)[0] for f in folds)/5.
        z=evaluate(head,(t-mu)/sd)
        add[:,old:stop]=z[:,None]
        live[:,:stop]=z[:,:1]
        low[:,:old]=np.minimum(low[:,:old],z[:,:1])
        low[:,old:stop]=z[:,:1]
        old=stop
    r,m,j,h,oracle,full=np.moveaxis(add,2,0)
    return np.stack((g+r,g,g+m,g+j,g+h,g+oracle,g+full,g+np.minimum(r,0.),g+np.maximum(r,0.),
                     g+live,g+low,r,m,oracle,j,h),axis=2)


class Bank(RegisteredBank):
    version,methods,primary=VERSION,METHODS,PRIMARY
    input_shape,width,aux=INPUT,WIDTH,AUX
    measure=staticmethod(measure)
    calibrate=staticmethod(calibrate)
    scores=staticmethod(scores)
    combine=staticmethod(combine)
