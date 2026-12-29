"""Compare enrollment-size mismatch with paired four-shot trials in each historical library."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import softmax
from experiments.pamf_phase2_practical.io import require
from . import orbit_covariance_verifier as cov
from .orbit_covariance_verifier import STAGES,WIDTH,INPUT,encode,measure,fit,both,centered,validate

VERSION="osr-c8-matched-trials-v1"
KINDS=("balanced","gallery","count","original","unweighted","latest","joint")
METHODS=KINDS+tuple("raw_"+k for k in KINDS)
PRIMARY="balanced"


def folds(reference,arrivals=None):
    """Every pair uses the identical old prefix, slot removed, whitening and variance estimates."""
    n=len(reference)
    positive,negative=[],[]
    if arrivals is None:
        arrivals=np.empty((0,5,WIDTH))
    for i in range(5):
        model=fit(np.delete(reference,i,axis=1))[0]
        q=np.concatenate((reference[:,i],arrivals[:,i]))
        value=both(model,q)
        positive.append(value[:n])
        negative.append(value[n:])
    true=np.concatenate(positive)
    incoming=np.stack(negative,axis=1).reshape(len(arrivals)*5,n,2)
    return true,incoming


def scales(trials):
    result=[]
    for i in range(2):
        def gradient(t):
            g=t-1.
            for q,y,w in trials:
                z=q[:,:,i]
                d=z-z[np.arange(len(y)),y,None]
                g+=w*float((softmax(t*d,axis=1)*d).sum())/5.
            return g
        size=1.+sum(w*float(np.ptp(q[:,:,i],axis=1).sum())/5. for q,y,w in trials)
        result.append(brentq(gradient,1.-size,1.+size))
    return np.asarray(result)


def calibrate(values,error,picks):
    n=len(values)
    validate(picks,n)
    ab,au,b4,b5=[],[],[],[]
    steps=[]
    for old,size in zip(STAGES,STAGES[1:]):
        if size>n:
            break
        m=size-old
        labels=picks[5*(old-6):5*(size-6)]
        true,foreign=folds(values[:old],values[old:size])
        full=both(fit(values[:old])[0],values[old:size].reshape(-1,WIDTH))
        # Score both predictors on the same previously unseen incoming block using the deployed 5-shot shape.
        gain=[]
        if b4:
            left,right=scales(b4),scales(b5)
            for i in range(2):
                score=full[:,:,i]
                delta=centered(score,left[i])-centered(score,right[i])
                gain.append(float(delta[np.arange(len(labels)),labels].mean()))
        ab.append((true,np.tile(np.arange(old),5),m/old))
        au.append((true,np.tile(np.arange(old),5),1.))
        b4.append((foreign,labels,1.))
        b5.append((full,labels,1.))
        steps.append(dict(old=old,n=size,positive=len(true),negative=len(foreign),weight=m/old,
                          held_gain=gain,balanced=scales(ab).tolist(),b4=scales(b4).tolist(),b5=scales(b5).tolist()))
    a=scales([(folds(values)[0],np.tile(np.arange(n),5),1.)])
    if steps:
        a_h,a_u,h4,h5,a_last,b_last=[scales(s) for s in (ab,au,b4,b5,ab[-1:],b4[-1:])]
    else:
        a_h=a_u=h4=h5=a_last=b_last=a
    pars=np.stack((a,a_h,a_u,h4,h5,a_last,b_last))
    head,_=fit(values)
    return (head,pars),dict(history=steps,params=pars.tolist(),devices=n-6)


def scores(model,x,error):
    state,pars=model
    z=both(state,x)
    blocks=[]
    for i in (1,0):
        s=z[:,:,i]
        a,h,u,b4,b5,last,neg=(centered(s,k) for k in pars[:,i])
        blocks.extend((h-b4,h-b5,a-b4,a-b5,u-b4,last-neg,.5*(h-b4+a-b5)))
    out=np.stack(blocks,axis=2)
    require(np.isfinite(out).all(),"Nonfinite matched contrast")
    return out


class Bank(cov.Bank):
    version=VERSION
    methods=METHODS
    factor_shape=(7,2)
    estimator=staticmethod(calibrate)
    predict=staticmethod(scores)

    def verify(self,iq,name,margin,*,space,method=PRIMARY):
        return super().verify(iq,name,margin,space=space,method=method)
