"""Estimate nonmatching gallery popularity without a query bank; use one-packet angles."""
import numpy as np
from scipy.special import logsumexp,softmax
from experiments.pamf_phase2_practical.io import require
from . import set_logistic_verifier as trial,projected_roster_verifier as projected
from . import joint_history_verifier as history
from .association_verifier import WIDTH,AUX,INPUT,encode,measure,combine
from .frozen_registration import RegisteredBank

VERSION="osr-balanced-gallery-c8-v1"
FIELDS=("sink","column","center","include","binary","original")
METHODS=("sink","paired","guarded","column","center","include","binary","original","absolute",
         "named","latest","later","raw","raw_column","raw_original","raw_binary")
PRIMARY="sink"


def popularity(z,y=None):
    m,n=z.shape
    keep=np.ones((m,n),bool) if y is None else np.arange(n)[None,:]!=y[:,None]
    require(np.all(keep.sum(0)>0) and np.all(keep.sum(1)>0),"No impostor comparison")
    a=np.where(keep,z,-np.inf)
    def deviation(b):
        return np.max(abs(softmax(a+b,axis=1).mean(0)*n-1.))
    b=np.zeros(n)
    for step in range(1,501):
        row=logsumexp(a+b,axis=1,keepdims=True)
        update=-logsumexp(a-row,axis=0)
        update-=update.mean()
        error=np.max(abs(update-b))
        b=update
        if error<1.e-11:
            break
    require(deviation(b)<1.e-8,"Unbalanced impostor marginals")
    column=-logsumexp(a,axis=0)+np.log(keep.sum(0))
    center=-np.where(keep,z,0.).sum(0)/keep.sum(0)
    return (b,column-column.mean(),center-center.mean()),dict(steps=step,pre=float(deviation(0.)),
                      post=float(deviation(b)),range=float(np.ptp(b)))


def positions(state,x,e):
    n,ref,head,coef,deltas=state
    z=projected.logits(trial.comparisons(ref,x,e),head)
    raw=z[:,:,1]
    t=np.stack([z[:,:,0 if j==4 else 1]+b for j,b in enumerate(coef)],axis=2)
    return raw,t


def calibrate(values,error):
    (base,states),info=projected.calibrate(values,error)
    models,rows=[],[]
    for n,ref,head,shift in states:
        v,y=trial.trials(values[:n],error[:n])
        z=projected.logits(v,head)
        coef,stats=popularity(z[:,:,1],y)
        complete,_=popularity(z[:,:,1])
        binary,_=popularity(z[:,:,0],y)
        biases=coef+(complete[0],binary[0],np.zeros(n))
        d=tuple(projected.estimate(z[:,:,0 if j==4 else 1]+b,y) for j,b in enumerate(biases[:-1]))+(shift[1],)
        arrival=None
        if models:
            old=models[-1][0]
            _,f=positions(models[-1],values[old:n].reshape(-1,WIDTH),error[old:n].reshape(-1,AUX))
            probability=softmax(f,axis=1).mean(0)
            kl=(probability*np.log((old*probability).clip(1.e-300))).sum(0)
            arrival=dict(count=len(f),kl=kl.tolist(),top=probability.max(0).tolist())
        rows.append(dict(n=n,**stats,deltas=list(d),arrival=arrival))
        models.append((n,ref,head,biases,d))
    return (base,models),dict(popularity=rows,**info)


def scores(model,x,e):
    base,states=model
    prior=history.scores(base,x,e)
    a=prior[:,:,history.METHODS.index("paired")]
    b=prior[:,:,history.METHODS.index("guarded")]
    extra=np.empty((*a.shape,8))
    start=0
    for state in states:
        n,ref,head,coef,deltas=state
        _,t=positions(state,x,e)
        for j,d in enumerate(deltas):
            score,named=projected.score(t[:,:,j],d)
            extra[:,start:n,j]=score[:,None]
            if j==0:
                now=score[:,None]
                extra[:,start:n,6]=(logsumexp(t[:,:,0],axis=1)-np.log(n))[:,None]
                extra[:,start:n,7]=named[:,start:n]
        start=n
    r,c,m,i,g,o,v,u=np.moveaxis(extra,2,0)
    return np.stack((a+r,a,b,a+c,a+m,a+i,a+g,a+o,a+v,a+u,a+now,a+r*(np.arange(n)>=6),
                     r,c,o,g),axis=2)


class Bank(RegisteredBank):
    version,methods,primary=VERSION,METHODS,PRIMARY
    input_shape,width,aux=INPUT,WIDTH,AUX
    measure=staticmethod(measure)
    calibrate=staticmethod(calibrate)
    scores=staticmethod(scores)
    combine=staticmethod(combine)
