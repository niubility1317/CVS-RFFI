"""Remove the expected within-device noise in class-mean scatter, using only current supports."""
import numpy as np
from experiments.pamf_phase2_practical.io import require
from . import protected_cohort_verifier as guard
from .association_verifier import WIDTH,AUX,INPUT,NATIVE,encode,measure,combine
from .frozen_registration import RegisteredBank

VERSION="osr-mean-scatter-old-f0-c8-v1"
FIELDS=("corrected","plain","weight","signed","residual","cosine","joint","joint_plain",
        "joint_weight","joint_signed","joint_residual","joint_cosine")
METHODS=("corrected","guarded",*FIELDS[1:],"hard","plain_hard","joint_hard")
PRIMARY="corrected"


def fit(a):
    """Class-balanced scatter, in the thin QR basis of the observations."""
    n,k,d=a.shape
    mu=a.mean((0,1))
    q,z=np.linalg.qr((a-mu).reshape(-1,d).T,mode="reduced")
    data=z.T.reshape(n,k,-1)
    centers=data.mean(1)
    within=(data-centers[:,None]).reshape(n*k,-1)
    B=centers.T@centers/n
    W=within.T@within/(n*(k-1))
    adjustment=(n-1.)/(n*k)*W
    def basis(C):
        eig,v=np.linalg.eigh(C)
        keep=eig>max(1.e-12,float(abs(eig).max())*1.e-9)
        return q@v[:,keep],eig[keep]
    base,_=basis(B)
    C=B-adjustment
    directions,positive=basis(C)
    eigen=np.linalg.eigvalsh(C)
    stats=dict(rank=base.shape[1],positive=len(positive),observed=float(np.trace(B)),
               correction=float(np.trace(adjustment)),trace=float(np.trace(C)),
               overlap=float(np.sum((directions.T@base)**2)/max(base.shape[1],1)),
               negative=float(-np.sum(np.minimum(eigen,0.))))
    return (mu,q,C,base,directions,positive,a.mean(1)-mu),stats


def values(model,x):
    mu,q,C,base,U,d,centers=model
    z=x-mu
    mass=(z*z).sum(1).clip(1.e-12)
    small=z@q
    signed=(small*(small@C)).sum(1)/mass
    def projected(basis):
        return np.square(z@basis).sum(1)/mass
    def logit(p):
        return .5*(np.log(p.clip(1.e-12))-np.log((1.-p).clip(1.e-12)))
    p=projected(U)
    weighted=(np.square(z@U)*d).sum(1)/mass
    offset=np.sqrt(np.maximum(mass*(1.-p),0.))
    cosine=z@centers.T/np.sqrt(mass[:,None]*np.square(centers).sum(1).clip(1.e-12))
    return np.column_stack((logit(p),logit(projected(base)),weighted,signed,-offset,cosine.max(1)))


def statistics(pair,x):
    return np.column_stack((values(pair[0],x[:,:160]),values(pair[1],x[:,:NATIVE])))


def calibrate(values,error):
    states,info=guard.calibrate(values,error)
    x=values[:6]
    past=[]
    records=[]
    for j in range(5):
        train=np.delete(x,j,axis=1)
        a,one=fit(train[:,:,:160])
        b,many=fit(train[:,:,:NATIVE])
        reference=statistics((a,b),x[:,j])
        records.append(dict(slot=j,one=one,many=many))
        past.append(((a,b),np.sort(reference,axis=0)))
    info.update(fields=FIELDS,folds=records)
    return (states,past),info


def scores(model,x,e):
    states,past=model
    g=guard.scores(states,x,e)[:,:,0]
    counts=np.zeros((len(x),len(FIELDS)),dtype=int)
    for pair,ref in past:
        t=statistics(pair,x)
        for i in range(len(FIELDS)):
            counts[:,i]+=np.searchsorted(ref[:,i],t[:,i],side="right")
    ratio=np.log((1.+counts)/3.1)
    cols=(ratio[:,:1],g,*(a[:,None] for a in ratio.T[1:]),ratio[:,:1],ratio[:,1:2],ratio[:,6:7])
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
