"""Decompose within-transmitter agreement into clock offset and measurement precision."""
import numpy as np
from .association_verifier import (WIDTH,AUX,INPUT,NATIVE,encode,measure,unit,combine,
                                   gallery,matching,assignment)
from .frozen_registration import RegisteredBank

VERSION="osr-packet-clock-components-c8-v1"
FIELDS=("alignment","frequency","precision","frequency_credit","precision_credit",
        "paired","between","log_density","equal","sig","pa","time")
METHODS=FIELDS+("raw","raw_frequency","raw_precision","raw_paired","raw_between","raw_equal")
PRIMARY="alignment"


def within(a,b,*,equal=False):
    """Randomly and independently permute the k clock readings within each device."""
    x=a-a.mean(2,keepdims=True)
    y=b-b.mean(2,keepdims=True)
    dot=(x*y).sum(2)
    var=(x*x).sum(2)*(y*y).sum(2)/(a.shape[2]-1)
    if equal:
        t=np.divide(dot,np.sqrt(var),out=np.zeros_like(dot),where=var>1.e-24)
        return t.sum(1)/np.sqrt((var>1.e-24).sum(1).clip(1))
    return dot.sum(1)/np.sqrt(var.sum(1)).clip(1.e-12)


def clock_terms(x,e,f,r,extra):
    def response(centers,error):
        variance=(e[:,0,None,None]+error[None]+2.*extra).clip(1.e-12)
        p=-.5*((x[:,-1,None,None]-centers[None])**2/variance+np.log(variance))
        return np.exp(p-p.max((1,2),keepdims=True)),p
    score,log= response(f,r)
    freq=response(f,r.mean(1,keepdims=True))[0]
    precision=response(f.mean(1,keepdims=True),r)[0]
    return score,log,freq,precision


def evaluate(g,x,e):
    mean,v,f,err,extra=g
    q=unit(x[:,:NATIVE].reshape(-1,8,320)-mean)
    sim=np.einsum("bwc,nkwc->bnkw",q,v,optimize=True)
    a=sim.mean(3)
    b,p,freq,precision=clock_terms(x,e,f,err,extra)
    z,t,u=within(a,b),within(a,freq),within(a,precision)
    paired=assignment(matching(a,b,"paired"))[0]
    between=assignment(matching(a,b,"all"))[0]
    terms=[z,t,u,.5*(z+t-u),.5*(z+u-t),paired,between,within(a,p),within(a,b,equal=True),
           within(sim[:,:,:,5:8].mean(3),b),within(sim[:,:,:,4],b),within(sim[:,:,:,2],b)]
    return np.column_stack(terms)


def episodes(x,e):
    n=len(x)
    pos,neg=[],[]
    for j in range(5):
        for omitted in range(n):
            keep=np.arange(n)!=omitted
            model=gallery(np.delete(x[keep],j,axis=1),np.delete(e[keep],j,axis=1))
            u=evaluate(model,x[:,j],e[:,j])
            pos.append(u[keep])
            neg.append(u[omitted])
    return np.concatenate(pos),np.stack(neg)


def calibrate(values,error):
    positive,negative=episodes(values,error)
    a,b=positive.mean(0),negative.mean(0)
    v=.5*(positive.var(0,ddof=1)+negative.var(0,ddof=1))
    w=np.maximum(a-b,0.)/v.clip(1.e-10)
    params=np.stack((a,b,v,w))
    return (gallery(values,error),params),dict(fields=FIELDS,positive=len(positive),negative=len(negative),
                       parameters=params.tolist())


def scores(model,x,e):
    g,(a,b,v,w)=model
    raw=evaluate(g,x,e)
    z=w*(raw-.5*(a+b))
    data=np.column_stack((z,raw[:,[0,1,2,5,6,8]]))
    return np.broadcast_to(data[:,None,:],(len(x),len(g[2]),len(METHODS)))


class Bank(RegisteredBank):
    version,methods,primary=VERSION,METHODS,PRIMARY
    input_shape,width,aux=INPUT,WIDTH,AUX
    measure=staticmethod(measure)
    calibrate=staticmethod(calibrate)
    scores=staticmethod(scores)
    combine=staticmethod(combine)
