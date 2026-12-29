"""Predict a packet under a new device and a registered latent direction in matched views."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import ive,gammaln,hyp0f1,logsumexp
from experiments.pamf_phase2_practical.io import require
from . import joint_history_verifier as history,cross_view_verifier as views
from .association_verifier import WIDTH,AUX,INPUT,encode,measure,combine,unit
from .frozen_registration import RegisteredBank,STAGES

VERSION="osr-spherical-identity-c8-v1"
METHODS=("mixture","paired","gaussian","cosine","uniform","peak","named","current",
         "veto","admit","uncalibrated","guarded","raw","raw_gaussian","raw_cosine","raw_named")
PRIMARY="mixture"
FIELDS=("mixture","gaussian","cosine","uniform","peak")


def partition(d,k):
    """log E exp(k x_1) for a uniform direction on S^(d-1)."""
    k=np.asarray(k,dtype=float)
    a=d*.5
    safe=np.maximum(k,1.)
    large=gammaln(a)+(a-1.)*np.log(2./safe)+safe+np.log(ive(a-1.,safe))
    small=np.log(hyp0f1(a,.25*np.minimum(k,1.)**2))
    return np.where(k<1.,small,large)


def concentration(d,r):
    if r<=0.:
        return 0.
    def f(k):
        if k<1.:
            return k/d*hyp0f1(.5*d+1.,.25*k*k)/hyp0f1(.5*d,.25*k*k)-r
        return ive(.5*d,k)/ive(.5*d-1.,k)-r
    return brentq(f,0.,d/(1.-r))


def parameters(v):
    v=unit(v)
    n,k,d=v.shape
    centers=v.mean(1)
    mean=centers.mean(0)
    residual=(v-centers[:,None]).reshape(n*k,d)
    gram=residual@residual.T
    # Ambient coordinates include padding. Estimate a common effective angular dimension.
    dim=int(np.clip(1.+np.rint(np.trace(gram)**2/max(float((gram*gram).sum()),1.e-24)),2,1+n*(k-1)))
    sq=float((centers**2).sum())
    same=float(np.clip((k*sq/n-1.)/(k-1.),0.,1.-1.e-6))
    diff=float(np.clip((n*n*(mean@mean)-sq)/(n*(n-1)),0.,same))
    active=same>diff+1.e-10
    w=concentration(dim,np.sqrt(same)) if active else 0.
    b=concentration(dim,np.sqrt(diff/same)) if active and diff>0. else 0.
    W,B=1.-same,same-diff
    gain=k*B/(W+k*B)
    return (dim,centers,mean,w,b*unit(mean),k,W+B,W+(1.-gain)*B,gain,same,diff)


def radius(x,prior,w):
    q=(prior*prior).sum(1)[None,:]+w*w+2.*w*(x@prior.T)
    return np.sqrt(q.clip(0.))


def spherical(x,d,c,w):
    return partition(d,radius(x,c,w))-partition(d,np.linalg.norm(c,axis=1))


def likelihood(model,q):
    d,centers,mean,w,pole,k,T,P,gain,_,_=model
    x=unit(q)
    enrolled=centers*(k*w)
    full=spherical(x,d,enrolled+pole,w)-spherical(x,d,pole[None],w)
    flat=spherical(x,d,enrolled,w)-partition(d,w)
    pred=mean+gain*(centers-mean)
    u=((x-mean)**2).sum(1)
    v=((x*x).sum(1)[:,None]+(pred*pred).sum(1)-2.*x@pred.T).clip(0.)
    gauss=.5*d*(np.log(T/P)+u[:,None]/T-v/P)
    cos=d*(x@unit(centers).T)
    return np.stack((full,gauss,cos,flat),axis=2)


def fit(x):
    return [parameters(v) for v in views.groups(x)[1:]]


def readout(model,x):
    evidence=sum(likelihood(m,q) for m,q in zip(model,views.groups(x)[1:],strict=True))/len(model)
    mix=logsumexp(evidence,axis=1)-np.log(evidence.shape[1])
    named=evidence[:,:,0]
    return np.column_stack((mix,named.max(1))),named


def trials(v):
    n=len(v)
    positive,negative=[],[]
    for j in range(5):
        partial=np.delete(v,j,axis=1)
        for excluded in range(n):
            keep=np.arange(n)!=excluded
            z,_=readout(fit(partial[keep]),v[:,j])
            positive.append(z[keep])
            negative.append(z[excluded])
    return np.concatenate(positive),np.stack(negative)


def calibrate(values,error):
    base,info=history.calibrate(values,error)
    moments,log=[],[]
    for n in STAGES:
        if n>len(values):
            break
        v=values[:n]
        p,q=trials(v)
        a,b=p.mean(0),q.mean(0)
        var=.5*(p.var(0)+q.var(0))
        scale=(a-b)/var.clip(1.e-8)
        require(np.isfinite(scale).all(),"Invalid predictive calibration")
        model=fit(v)
        moments.append((n,model,.5*(a+b),scale))
        log.append(dict(n=n,positive=a.tolist(),negative=b.tolist(),variance=var.tolist(),
                    dimension=[m[0] for m in model],same=[m[-2] for m in model],different=[m[-1] for m in model],
                    within=[m[3] for m in model],between=[float(np.linalg.norm(m[4])) for m in model]))
    return (base,moments),dict(sphere=log,**info)


def scores(model,x,e):
    base,moments=model
    reference=history.scores(base,x,e)
    paired=reference[:,:,history.METHODS.index("paired")]
    guarded=reference[:,:,history.METHODS.index("guarded")]
    extra=np.empty((*paired.shape,7))
    start=0
    for n,state,mid,scale in moments:
        raw,named=readout(state,x)
        z=(raw-mid)*scale
        extra[:,start:n,:5]=z[:,None]
        extra[:,start:n,5]=named[:,start:n]
        extra[:,start:n,6]=raw[:,:1]
        start=n
    r,g,c,u,p,nm,direct=np.moveaxis(extra,2,0)
    return np.stack((paired+r,paired,paired+g,paired+c,paired+u,paired+p,paired+nm,paired+z[:,:1],
                     paired+np.minimum(r,0.),paired+np.maximum(r,0.),paired+direct,guarded,r,g,c,nm),axis=2)


class Bank(RegisteredBank):
    version,methods,primary=VERSION,METHODS,PRIMARY
    input_shape,width,aux=INPUT,WIDTH,AUX
    measure=staticmethod(measure)
    calibrate=staticmethod(calibrate)
    scores=staticmethod(scores)
    combine=staticmethod(combine)
