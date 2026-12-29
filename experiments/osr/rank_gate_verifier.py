"""At enrollment, cap acceptance by ranks of positive probes from a matched gallery."""
import numpy as np
from experiments.pamf_phase2_practical.io import require
from . import protected_cohort_verifier as guard
from .association_verifier import WIDTH,AUX,INPUT,encode,measure,gallery,combine
from .frozen_registration import RegisteredBank,STAGES

VERSION="osr-rank-cap-f0-c8-v1"
METHODS=("birth","guarded","ten","current","worst","equal","pa","mean","mean_ten",
         "soft","new_only","live")
PRIMARY="birth"


def fit(x,e):
    """Inside each outer slot, leave one of the four remaining slots for trial scoring."""
    n,k=x.shape[:2]
    pos,neg=[],[]
    for j in range(k):
        for i in range(n):
            keep=np.arange(n)!=i
            g=gallery(np.delete(x[keep],j,axis=1),np.delete(e[keep],j,axis=1))
            t=guard.evaluate(g,x[:,j],e[:,j])
            pos.append(t[keep])
            neg.append(t[i])
    (center,w),_=guard.weights(np.concatenate(pos),np.stack(neg),n)
    return gallery(x,e),center,w[:,[0,3,4]]


def evaluate(model,x,e):
    g,center,w=model
    return (guard.evaluate(g,x,e)-center)@w


def folds(x,e):
    out=[]
    for j in range(5):
        state=fit(np.delete(x,j,axis=1),np.delete(e,j,axis=1))
        held=evaluate(state,x[:,j],e[:,j])
        out.append((state,np.sort(held,axis=0)))
    return out


def rank(models,x,e):
    """One query record at a time in the sense of dependence, vectorized over records."""
    n=len(models[0][1])
    count=np.zeros((len(x),3),dtype=int)
    for state,ref in models:
        s=evaluate(state,x,e)
        for j in range(3):
            count[:,j]+=np.searchsorted(ref[:,j],s[:,j],side="right")
    return (count+1.)/(5*n+1.),(count+5.)/(5*n+5.)


def calibrate(values,error):
    states,info=guard.calibrate(values,error)
    parts=[]
    for n,stage in zip(STAGES,info["stages"]):
        models=folds(values[:n],error[:n])
        parts.append(models)
        ref=np.stack([v for _,v in models])
        stage.update(calibration_size=int(len(ref)*n),min_rank=1./(5*n+1),
            min_mean=1./(n+1),reference_mean=ref.mean((0,1)).tolist(),reference_sd=ref.std((0,1)).tolist())
    return (states,parts),info


def scores(model,x,e):
    states,parts=model
    g=guard.scores(states,x,e)
    n=states[-1][0]
    p,mean=map(np.stack,zip(*(rank(models,x,e) for models in parts)))
    out=np.empty((len(x),n,len(METHODS)))
    old=0
    for j,(stop,*_) in enumerate(states):
        q=p[j,:,0]
        stage=slice(old,stop)
        target=out[:,stage]
        target[:,:,1]=g[:,stage,0]
        raw=np.log(q/.02)
        target[:,:,0]=raw[:,None]
        target[:,:,2]=np.log(q/.1)[:,None]
        target[:,:,3]=np.log(p[-1,:,0]/.02)[:,None]
        target[:,:,4]=np.log(p[j:,:,0].min(0)/.02)[:,None]
        target[:,:,5:7]=np.log(p[j,:,1:]/.02)[:,None,:]
        target[:,:,7:9]=np.log(mean[j,:,0,None]/[.02,.1])[:,None,:]
        target[:,:,9]=g[:,stage,0]+np.minimum(0.,raw[:,None])
        target[:,:,10]=np.where(stop==n,raw,np.log(50.))[:,None]
        target[:,:,11]=g[:,stage,1]
        old=stop
    return out


def decision(margin,raw):
    baseline=combine(margin,raw[...,1])
    result=np.minimum(baseline[...,None],raw)
    result[...,1]=baseline
    result[...,9]=combine(margin,raw[...,9])
    result[...,11]=np.minimum(combine(margin,raw[...,11]),raw[...,0])
    return result


def fuse(control,measurement,keys,bases):
    return np.concatenate((control,measurement,*(decision(control[:,:,keys.index(k)],measurement)
                            for k in bases)),axis=2)


class Bank(RegisteredBank):
    version,methods,primary=VERSION,METHODS,PRIMARY
    input_shape,width,aux=INPUT,WIDTH,AUX
    measure=staticmethod(measure)
    calibrate=staticmethod(calibrate)
    scores=staticmethod(scores)

    def verify(self,iq,name,margin,*,space,method=PRIMARY):
        require(space and space==self.space and name in self.names and method in METHODS
                and iq.shape==INPUT and np.isfinite(margin),"Wrong observation, rule or name")
        data=scores(self.model,*measure(iq[None]))[0,self.names.index(name)]
        m=float(decision(margin,data)[METHODS.index(method)])
        return dict(candidate=name,accepted=m>=0,output=name if m>=0 else None,margin=m)
