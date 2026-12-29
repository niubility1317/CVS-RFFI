"""Directional likelihood on the tangent plane of the support's mean direction."""
import numpy as np
from scipy.special import logsumexp
from experiments.pamf_phase2_practical.io import require
from . import spherical_identity_verifier as sphere, joint_history_verifier as history
from .association_verifier import WIDTH,AUX,INPUT,encode,measure,combine,unit
from .frozen_registration import RegisteredBank,STAGES

VERSION="osr-tangent-prediction-c8-v1"
METHODS=("tangent","paired","original","centered","whitened","gaussian","cosine","peak",
         "veto","admit","now","named","raw","raw_original","raw_centered","raw_whitened")
PRIMARY="tangent"
FIELDS=("tangent","original","centered","whitened","gaussian","cosine","peak")


def tangent(v,pole):
    return unit(v-(v@pole)[...,None]*pole)


def factor(x):
    """The null space is left intact. Downweight only observed within-device variation."""
    n,k,d=x.shape
    r=(x-x.mean(1,keepdims=True)).reshape(n*k,d)
    gram=r@r.T
    norm=float(np.trace(gram))
    scale=(gram*gram).sum()/max(norm,1.e-12)
    val,U=np.linalg.eigh(gram)
    keep=val>max(norm*1.e-12,1.e-20)
    tau=val[keep]
    V=(U[:,keep].T@r)/np.sqrt(tau[:,None])
    return V,1.-1./np.sqrt(1.+tau/max(scale,1.e-12))


def transform(v,op):
    V,w=op
    return unit(v-((v@V.T)*w)@V)


def fit(x):
    models=[]
    for raw in sphere.views.groups(x)[1:]:
        v=unit(raw)
        mean=v.mean((0,1))
        pole=unit(mean)
        t=tangent(v,pole)
        op=factor(t)
        fits=tuple(sphere.parameters(a) for a in (t,raw,unit(v-mean),transform(t,op)))
        models.append((mean,pole,op,fits))
    return models


def readout(models,x):
    evidence=0.
    for (mean,pole,op,fits),q in zip(models,sphere.views.groups(x)[1:],strict=True):
        v=unit(q)
        t=tangent(v,pole)
        z=sphere.likelihood(fits[0],t)
        other=[sphere.likelihood(f,a)[:,:,0] for f,a in zip(fits[1:],(q,unit(v-mean),transform(t,op)),strict=True)]
        evidence+=np.stack((z[:,:,0],*other,z[:,:,1],z[:,:,2]),axis=2)
    evidence/=len(models)
    mix=logsumexp(evidence,axis=1)-np.log(evidence.shape[1])
    return np.column_stack((mix,evidence[:,:,0].max(1))),evidence[:,:,0]


def calibrate(values,error):
    base,info=history.calibrate(values,error)
    stages,logs=[],[]
    for n in STAGES:
        if n>len(values):
            break
        pos,neg=[],[]
        for j in range(5):
            reduced=np.delete(values[:n],j,axis=1)
            for name in range(n):
                keep=np.arange(n)!=name
                q,_=readout(fit(reduced[keep]),values[:n,j])
                pos.append(q[keep])
                neg.append(q[name])
        p,q=np.concatenate(pos),np.stack(neg)
        a,b=p.mean(0),q.mean(0)
        var=.5*(p.var(0)+q.var(0))
        w=(a-b)/var.clip(1.e-8)
        require(np.isfinite(w).all(),"Invalid tangent calibration")
        models=fit(values[:n])
        stages.append((n,models,.5*(a+b),w))
        stats=[[[m[0],m[-2],m[-1]] for m in row[-1]] for row in models]
        logs.append(dict(n=n,positive=a.tolist(),negative=b.tolist(),variance=var.tolist(),views=stats))
    return (base,stages),dict(tangent=logs,**info)


def scores(model,x,e):
    base,stages=model
    paired=history.scores(base,x,e)[:,:,history.METHODS.index("paired")]
    extra=np.empty((*paired.shape,8))
    old=0
    for n,models,mid,w in stages:
        raw,named=readout(models,x)
        z=(raw-mid)*w
        extra[:,old:n,:7]=z[:,None]
        extra[:,old:n,7]=named[:,old:n]
        old=n
    r,a,b,c,g,d,p,u=np.moveaxis(extra,2,0)
    return np.stack((paired+r,paired,paired+a,paired+b,paired+c,paired+g,paired+d,paired+p,
                     paired+np.minimum(r,0.),paired+np.maximum(r,0.),paired+z[:,:1],paired+u,r,a,b,c),axis=2)


class Bank(RegisteredBank):
    version,methods,primary=VERSION,METHODS,PRIMARY
    input_shape,width,aux=INPUT,WIDTH,AUX
    measure=staticmethod(measure)
    calibrate=staticmethod(calibrate)
    scores=staticmethod(scores)
    combine=staticmethod(combine)
