"""Ask the remaining views to predict the held view using a shared enrolled identity."""
import numpy as np
from scipy.special import logsumexp,log_softmax,softmax
from experiments.pamf_phase2_practical.io import require
from . import protected_cohort_verifier as guard
from .association_verifier import WIDTH,AUX,INPUT,NATIVE,encode,measure,combine
from .frozen_registration import RegisteredBank

VERSION="osr-initial-view-transfer-f0-c8-v1"
FIELDS=("transfer","product","mixture","pair","gain","full","normal","raw","conditional",
        "confidence","self","permuted")
METHODS=("transfer","guarded",*FIELDS[1:],"hard","gain_hard","confidence_hard")
PRIMARY="transfer"


def groups(x):
    z=x[...,:NATIVE].reshape(*x.shape[:-1],8,320)
    return [z[...,i,:] for i in range(5)]+[z[...,5:,:].reshape(*x.shape[:-1],960)/np.sqrt(3.)]


def fit(x):
    result=[]
    for v in groups(x):
        n,k,d=v.shape
        c=v.mean(1)
        a=(v-c[:,None]).reshape(n*k,d)
        gram=a@a.T/(n*(k-1))
        scale=max(float(np.trace(gram)),1.e-12)
        dim=float(np.clip(scale**2/max(np.sum(gram*gram),1.e-24),1.,n*(k-1)))
        result.append((c,scale*(1.+1./k),dim))
    return result


def likelihood(model,x):
    ds,pooled,rank=[],[],[]
    for (center,tau,d),q in zip(model,groups(x),strict=True):
        mu=center.mean(0)
        x0=q-mu
        v=center-mu
        r=(x0*x0).sum(1)
        ds.append((r[:,None]+(v*v).sum(1)-2.*x0@v.T).clip(0.)/tau)
        pooled.append(r/tau)
        rank.append(d)
    dist=np.stack(ds,axis=1)
    dim=np.array(rank)[None,:,None]
    student=-.5*(4.+dim)*np.log1p(.5*dim*dist)
    gaussian=-.5*dim*dist
    return student,gaussian,dist,np.stack(pooled,axis=1)


def transfer(ell):
    a=log_softmax(ell,axis=2)
    others=(ell.sum(1,keepdims=True)-ell)/(ell.shape[1]-1)
    b=log_softmax(others,axis=2)
    return logsumexp(a+b,axis=2)+np.log(ell.shape[2]),b


def statistics(model,x):
    all_views,normal,dist,pooled=likelihood(model,x)
    # Do not count the fused final embedding as independent of its five sources.
    ell=all_views[:,1:]
    n=ell.shape[2]
    a=log_softmax(ell,axis=2)
    evidence,logp=transfer(ell)
    product=logsumexp(a.sum(1),axis=1)+(ell.shape[1]-1)*np.log(n)
    mixture=logsumexp(ell.mean(1),axis=1)-logsumexp(ell,axis=2).mean(1)
    p=np.exp(a)
    joint=p@p.swapaxes(1,2)
    i,j=np.triu_indices(ell.shape[1],1)
    pair=joint[:,i,j].mean(1)
    gain=(pooled[:,1:]-(np.exp(logp)*dist[:,1:]).sum(2)).mean(1)
    conditional=(logsumexp(logp+ell,axis=2)).mean(1)
    top=log_softmax(ell.mean(1),axis=1).max(1)
    self_fit=(p*p).sum(2).mean(1)
    # Mean likelihood after an independently uniform derangement of the tested view.
    same=np.exp(evidence)/n
    alternative=np.log(n*np.maximum(1.-same,1.e-14)/(n-1)).mean(1)
    return np.column_stack((evidence.mean(1),product,mixture,pair,gain,transfer(all_views)[0].mean(1),
            transfer(normal[:,1:])[0].mean(1),transfer(-dist[:,1:])[0].mean(1),conditional,top,self_fit,alternative))


def calibrate(values,error):
    states,info=guard.calibrate(values,error)
    folds,record=[],[]
    for j in range(5):
        m=fit(np.delete(values[:6],j,axis=1))
        trial=statistics(m,values[:6,j])
        folds.append((m,np.sort(trial,axis=0)))
        record.append(dict(slot=j,scale=[v for _,v,_ in m],dim=[d for _,_,d in m],
                     positive=trial.mean(0).tolist()))
    info.update(fields=FIELDS,folds=record)
    return (states,folds),info


def scores(model,x,e):
    states,folds=model
    g=guard.scores(states,x,e)[:,:,0]
    counts=np.zeros((len(x),len(FIELDS)),dtype=int)
    for state,ref in folds:
        t=statistics(state,x)
        for i in range(len(FIELDS)):
            counts[:,i]+=np.searchsorted(ref[:,i],t[:,i],side="right")
    ratio=np.log((1.+counts)/3.1)
    cols=(ratio[:,:1],g,*(a[:,None] for a in ratio.T[1:]),ratio[:,:1],ratio[:,4:5],ratio[:,9:10])
    return np.stack(np.broadcast_arrays(*cols),axis=2)


def decision(margin,raw,original):
    q=raw[...,1]
    base=combine(margin,q)
    result=combine(np.asarray(margin)[...,None],q[...,None]+np.minimum(raw,0.))
    result[...,1]=base
    result[...,13:]=np.minimum(base[...,None],raw[...,13:])
    return np.where(np.asarray(original)[...,None],result,base[...,None])


def fuse(control,measurement,keys,bases):
    original=np.arange(control.shape[1])<6
    return np.concatenate((control,measurement,*(decision(control[:,:,keys.index(k)],measurement,original)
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
        j=self.names.index(name)
        data=scores(self.model,*measure(iq[None]))[0,j]
        value=float(decision(margin,data,j<6)[METHODS.index(method)])
        return dict(candidate=name,accepted=value>=0,output=name if value>=0 else None,margin=value)
