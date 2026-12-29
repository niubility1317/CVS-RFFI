"""Condition the entire score vector on its direction after removing arbitrary offset and scale."""
from functools import lru_cache
import numpy as np
from scipy.special import logsumexp,softmax,roots_genlaguerre,gammaln
from scipy.optimize import minimize
from experiments.pamf_phase2_practical.io import require
from . import set_logistic_verifier as logistic, joint_history_verifier as history
from .association_verifier import WIDTH,AUX,INPUT,encode,measure,combine
from .frozen_registration import RegisteredBank

VERSION="osr-projected-roster-c8-v1"
METHODS=("direction","paired","guarded","binary","set_base","binary_base","named","peak",
         "veto","admit","latest","initial","raw","raw_binary","raw_base","raw_selected")
PRIMARY="direction"


def positions(z):
    # The centered direction is sufficient for invariance to an affine score shift per packet.
    n=z.shape[1]
    d=z-z.mean(1,keepdims=True)
    r=np.linalg.norm(d,axis=1,keepdims=True)
    c=np.divide(d,r*np.sqrt(1.-1./n),out=np.zeros_like(d),where=r>1.e-12)
    return c.clip(-1.,1.),r>1.e-12


@lru_cache(maxsize=None)
def radial(d,points=64):
    value,weight=roots_genlaguerre(points,.5*d-1.)
    return np.sqrt(2.*value),np.log(weight)-gammaln(.5*d)


def evidence(c,d,delta,points=64):
    radius,weight=radial(d,points)
    return logsumexp(weight+delta*c[...,None]*radius,axis=-1)-.5*delta**2


def estimate(z,y):
    c,valid=positions(z)
    truth=c[np.arange(len(y)),y]
    n=z.shape[1]
    r,lw=radial(n-1)
    def fit(parameter):
        delta=float(parameter[0])
        lr=evidence(truth,n-1,delta)*valid[:,0]
        gradient=(softmax(lw+delta*truth[:,None]*r,axis=1)@r*truth-delta)*valid[:,0]
        return .5*delta**2/n-lr.mean(),np.array([delta/n-gradient.mean()])
    opt=minimize(fit,[0.],method="L-BFGS-B",jac=True,bounds=[(0.,None)],
                 options=dict(ftol=1.e-12,gtol=1.e-8))
    require(opt.success and np.isfinite(opt.x).all(),"Failed to estimate relative shift")
    return float(opt.x[0])


def score(z,delta):
    n=z.shape[1]
    c,valid=positions(z)
    named=evidence(c,n-1,delta)*valid
    pooled=logsumexp(named,axis=1)-np.log(n)
    return pooled,named


def logits(points,head):
    mu,sd,w=head
    return ((points-mu)/sd)@w[:-1,:2]+w[-1,:2]


def calibrate(values,error):
    (base,states),stats=logistic.calibrate(values,error)
    observations,logs=[],[]
    for n,ref,head in states:
        pairs,y=logistic.trials(values[:n],error[:n])
        z=logits(pairs,head)
        pars=[]
        for mode,j in (("binary",0),("set",1)):
            x=z[:,:,j]
            delta=estimate(x,y)
            c,_=positions(x)
            r=evidence(c,n-1,delta)
            high=evidence(c,n-1,delta,128)
            logs.append(dict(n=n,mode=mode,delta=delta,max_error=float(np.max(abs(r-high))),
                       true=float(c[np.arange(len(y)),y].mean()),largest=float(c.max(1).mean())))
            pars.append(delta)
        observations.append((n,ref,head,tuple(pars)))
    return (base,observations),dict(projected=logs,**stats)


def scores(model,x,e):
    base,states=model
    old=history.scores(base,x,e)
    a=old[:,:,history.METHODS.index("paired")]
    b=old[:,:,history.METHODS.index("guarded")]
    extra=np.empty((*a.shape,6))
    start=0
    for n,ref,head,par in states:
        z=logits(logistic.comparisons(ref,x,e),head)
        binary,_=score(z[:,:,0],par[0])
        current,named=score(z[:,:,1],par[1])
        original=logsumexp(z,axis=1)-np.log(n)
        extra[:,start:n,:5]=np.column_stack((current,binary,original[:,1],original[:,0],
                                          named.max(1)))[:,None]
        extra[:,start:n,5]=named[:,start:n]
        start=n
    r,g,v,h,p,j=np.moveaxis(extra,2,0)
    return np.stack((a+r,a,b,a+g,a+v,a+h,a+j,a+p,a+np.minimum(r,0.),a+np.maximum(r,0.),
                     a+current[:,None],a+r*(np.arange(n)<6),r,g,v,j),axis=2)


class Bank(RegisteredBank):
    version,methods,primary=VERSION,METHODS,PRIMARY
    input_shape,width,aux=INPUT,WIDTH,AUX
    measure=staticmethod(measure)
    calibrate=staticmethod(calibrate)
    scores=staticmethod(scores)
    combine=staticmethod(combine)
