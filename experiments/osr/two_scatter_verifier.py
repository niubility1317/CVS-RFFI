"""Predict a new packet from an anisotropic latent device model fitted only on enrollment."""
import numpy as np
from scipy.linalg import eigh
from scipy.special import logsumexp
from experiments.pamf_phase2_practical.io import require
from . import joint_history_verifier as history
from .association_verifier import WIDTH,AUX,INPUT,encode,measure,combine,NATIVE,unit
from .frozen_registration import RegisteredBank,STAGES
from .compact_bank import WIDTHS

VERSION="osr-two-scatter-predictive-c8-v1"
METHODS=("full","paired","guarded","span","empirical","spherical","best","named","veto","admit",
         "current","later","raw","raw_span","raw_emp","raw_iso")
PRIMARY="full"


def native(x):
    v=x[...,:NATIVE].reshape(*x.shape[:-1],8,320)
    return np.concatenate([unit(v[...,j,:w]) for j,w in enumerate(WIDTHS)],axis=-1)/np.sqrt(8.)


def shrink(cov,dof,d):
    tr=float(np.trace(cov))
    energy=float(np.sum(cov*cov))
    top=(1.-2./d)*energy+tr**2
    bottom=(dof+1.-2./d)*(energy-tr**2/d)
    rho=min(1.,top/bottom) if bottom>0. else 1.
    return rho,tr/d


def posterior(lam,k):
    ratio=k*lam/(1.+k*lam)
    return ratio,1.+lam/(1.+k*lam),1.+lam


def fit(v):
    n,k,d=v.shape
    center=v.mean((0,1))
    X=(v-center).reshape(n*k,d)
    eig,U=np.linalg.eigh(X@X.T)
    select=eig>max(1.e-20,1.e-12*float(eig.max()))
    basis=(U[:,select].T@X)/np.sqrt(eig[select,None])
    z=(X@basis.T).reshape(n,k,len(basis))
    means=z.mean(1)
    noise=(z-means[:,None]).reshape(n*k,len(basis))
    W=noise.T@noise/(n*(k-1))
    C=means.T@means/(n-1)
    rw,w=shrink(W,n*(k-1),d)
    rc,c=shrink(C,n-1,d)
    eye=np.eye(len(basis))
    models=[]
    for a,b in ((rw,rc),(rw,0.),(1.,1.)):
        floor=max(w*a,1.e-15)
        lam,P=eigh((1.-b)*C+b*c*eye,(1.-a)*W+floor*eye)
        between=np.maximum(lam-1./k,0.)
        unseen=max(b*c/floor-1./k,0.)
        models.append((P,means@P,between,floor,unseen))
    detail=dict(rank=len(basis),dimension=d,within=rw,total=rc,noise=w,centers=c,
                active=int((models[0][2]>0.).sum()),outside=models[0][-1])
    return (center,basis,models,k),detail


def readout(state,x):
    center,basis,models,k=state
    a=x-center
    z=a@basis.T
    remaining=(np.sum(a*a,axis=1)-np.sum(z*z,axis=1)).clip(0.)
    count=len(center)-len(basis)
    values=[]
    def mean(s):
        return logsumexp(s,axis=1)-np.log(s.shape[1])
    for i,(P,M,lam,floor,unseen) in enumerate(models):
        q=z@P
        r,s,t=posterior(lam,k)
        mu=M*r
        # Predictive known minus marginal unknown. Integrate the complement by residual energy.
        offset=.5*np.log(t/s).sum()+.5*((1./t-1./s)*q*q).sum(1)
        support=(q/s)@mu.T-.5*(mu*mu/s).sum(1)
        visible=offset[:,None]+support
        _,vs,vt=posterior(unseen,k)
        extra=.5*(count*np.log(vt/vs)+(1./vt-1./vs)*remaining/floor)
        full=visible+extra[:,None]
        values.append(mean(full))
        if i==0:
            named=full
            span=mean(visible)
    return np.column_stack((values[0],span,values[1],values[2],named.max(1))),named


def calibration_rows(v):
    pos,neg=[],[]
    for j in range(5):
        ref=np.delete(v,j,axis=1)
        for i in range(len(v)):
            mask=np.arange(len(v))!=i
            score,_=readout(fit(ref[mask])[0],v[:,j])
            pos.append(score[mask])
            neg.append(score[i])
    return np.concatenate(pos),np.stack(neg)


def calibrate(values,error):
    base,info=history.calibrate(values,error)
    states,records=[],[]
    for n in STAGES:
        if n>len(values):
            break
        v=native(values[:n])
        a,b=calibration_rows(v)
        model,detail=fit(v)
        mean=.5*(a.mean(0)+b.mean(0))
        var=.5*(a.var(0)+b.var(0))
        w=(a.mean(0)-b.mean(0))/var.clip(1.e-10)
        require(np.isfinite(w).all(),"Nonfinite enrollment calibration")
        states.append((n,model,mean,w))
        records.append(dict(n=n,known=a.mean(0).tolist(),foreign=b.mean(0).tolist(),
                            slope=w.tolist(),**detail))
    return (base,states),dict(scatter=records,**info)


def scores(model,x,e):
    base,states=model
    prior=history.scores(base,x,e)
    a=prior[:,:,history.METHODS.index("paired")]
    b=prior[:,:,history.METHODS.index("guarded")]
    extra=np.empty((*a.shape,6))
    start=0
    v=native(x)
    for n,state,mean,w in states:
        values,named=readout(state,v)
        current=(values-mean)*w
        extra[:,start:n,:5]=current[:,None]
        extra[:,start:n,5]=(named[:,start:n]-mean[-1])*w[-1]
        start=n
    full,span,emp,spherical,best,who=np.moveaxis(extra,2,0)
    return np.stack((a+full,a,b,a+span,a+emp,a+spherical,a+best,a+who,a+np.minimum(full,0.),
                     a+np.maximum(full,0.),a+current[:,:1],a+full*(np.arange(n)>=6),
                     full,span,emp,spherical),axis=2)


class Bank(RegisteredBank):
    version,methods,primary=VERSION,METHODS,PRIMARY
    input_shape,width,aux=INPUT,WIDTH,AUX
    measure=staticmethod(measure)
    calibrate=staticmethod(calibrate)
    scores=staticmethod(scores)
    combine=staticmethod(combine)
