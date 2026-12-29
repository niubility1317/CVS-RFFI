"""Score membership under matched omissions of one device and one support slot."""
import numpy as np
from scipy.special import logsumexp
from . import protected_cohort_verifier as guard,cross_view_verifier as views
from .association_verifier import WIDTH,AUX,INPUT,encode,measure,combine
from .frozen_registration import RegisteredBank,STAGES

VERSION="osr-device-omission-t4-f0-c8-v1"
METHODS=("mixture","guarded","absolute","relative","peak","named","mean","latest","survival",
         "veto","admit","plain","raw","raw_abs","raw_rel","raw_named")
PRIMARY="mixture"


def reference(x):
    """One set of centers, recomputing every scale and effective rank without the omitted identity."""
    n=len(x)
    models=[]
    for v in views.groups(x)[1:]:
        k,d=v.shape[1:]
        center=v.mean(1)
        noise=v-center[:,None]
        G=(noise.reshape(n*k,d)@noise.reshape(n*k,d).T).reshape(n,k,n,k)
        inner=np.einsum("irir->i",G)
        norm=(G*G).sum((1,3))
        omit=1.-np.eye(n)
        trace=omit@inner
        square=(omit@norm*omit).sum(1)
        scale=(1.+1./k)*trace/((n-1)*(k-1))
        rank=np.clip(trace**2/square.clip(1.e-24),1.,(n-1)*(k-1))
        models.append((center,scale.clip(1.e-12),rank))
    return models


def predictors(reference,x):
    n=len(reference[0][0])
    logit=np.zeros((len(x),n,n))
    for (centers,scale,rank),q in zip(reference,views.groups(x)[1:],strict=True):
        distance=((q*q).sum(1,keepdims=True)+(centers*centers).sum(1)-2.*q@centers.T).clip(0.)
        term=.5*rank[:,None]/scale[:,None]
        logit-=.5*(4.+rank[:,None])*np.log1p(distance[:,None,:]*term)
    logit/=len(reference)
    idx=np.arange(n)
    logit[:,idx,idx]=-np.inf
    absolute=logsumexp(logit,axis=2)-np.log(n-1.)
    peak=logit.max(2)
    return np.stack((absolute,peak-absolute),axis=2)


def train(a,b,n):
    pos=np.mean(a,axis=0)
    neg=np.mean(b,axis=0)
    V=.5*(np.cov(a.T)+np.cov(b.T))
    shrink=2./(n+2.)
    V=(1.-shrink)*V+shrink*np.diag(V.diagonal().clip(1.e-8))
    gap=pos-neg
    w=np.column_stack((np.linalg.solve(V,gap),np.diag(gap/V.diagonal()),
                       np.full(2,gap.sum()/V.sum())))
    info=dict(n=n,positive=len(a),negative=len(b),known=pos.tolist(),unknown=neg.tolist(),
           covariance=V.tolist(),weights=w.tolist(),separation=(gap@w).tolist())
    return (.5*(pos+neg),w),info


def calibration(x):
    n=len(x)
    trials=[]
    folds=[]
    for j in range(5):
        ref=reference(np.delete(x,j,axis=1))
        trials.append(predictors(ref,x[:,j]))
        folds.append(ref)
    t=np.stack(trials)
    same=np.eye(n,dtype=bool)
    params,info=train(t[:,~same].reshape(-1,2),t[:,same].reshape(-1,2),n)
    return (folds,params),info


def calibrate(values,error):
    states,info=guard.calibrate(values,error)
    banks=[]
    logs=[]
    for n,*_ in states:
        bank,record=calibration(values[:n])
        banks.append(bank)
        logs.append(record)
    info.update(omissions=logs)
    return (states,banks),info


def integrate(d):
    """Average only fits in which the hypothesized true name still has a prototype."""
    n=d.shape[1]
    named=(d.sum(1,keepdims=True)-d)/(n-1)
    mixture=logsumexp(named,axis=1,keepdims=True)-np.log(n)
    return mixture,named


def contributions(bank,x):
    folds,(c,w)=bank
    trial=sum(predictors(ref,x) for ref in folds)/len(folds)
    local=(trial-c)@w
    mixture,named=integrate(local)
    return mixture,named,local.mean(1,keepdims=True)


def scores(model,x,e):
    states,banks=model
    g=guard.scores(states,x,e)[:,:,0]
    sequence=[contributions(bank,x) for bank in banks]
    out=np.empty((len(x),states[-1][0],len(METHODS)))
    start=0
    for idx,(stop,*_) in enumerate(states):
        mix,named,average=sequence[idx]
        live=sequence[-1][0][:,:,0]
        floor=np.minimum.reduce([q[0][:,:,0] for q in sequence[idx:]])
        z,u,v,h=np.moveaxis(mix,2,0)
        select=named[:,start:stop,0]
        m=g[:,start:stop]
        terms=(m+z,m,m+u,m+v,m+h,m+select,m+average[:,:,0],m+live,m+floor,
               m+np.minimum(z,0.),m+np.maximum(z,0.),live,z,u,v,select)
        # Plain uses the current full-library correction without the protected base adjustment.
        out[:,start:stop]=np.stack(np.broadcast_arrays(*terms),axis=2)
        start=stop
    return out


class Bank(RegisteredBank):
    version,methods,primary=VERSION,METHODS,PRIMARY
    input_shape,width,aux=INPUT,WIDTH,AUX
    measure=staticmethod(measure)
    calibrate=staticmethod(calibrate)
    scores=staticmethod(scores)
    combine=staticmethod(combine)
