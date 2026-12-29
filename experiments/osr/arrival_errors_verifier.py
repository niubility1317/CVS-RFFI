"""Use actual prior false accepts to separate two types of arrival evidence."""
import numpy as np
from scipy.special import logsumexp
from experiments.pamf_phase2_practical.io import require
from . import cross_view_verifier as views,protected_cohort_verifier as guard
from .association_verifier import WIDTH,AUX,INPUT,encode,measure,combine
from .orbit_covariance_verifier import STAGES,validate

VERSION="osr-previous-errors-c8-v1"
METHODS=("robust","guarded","pooled","accepted","rejected","average","recent","live",
         "veto","admit","old_guard","raw","raw_pool","raw_accept","raw_reject","raw_latest")
PRIMARY="robust"


def score_vector(ref,q):
    # Absolute and relative evidence for every candidate in each of five views.
    h=views.likelihood(ref,q)[0][:,1:]
    center=logsumexp(h,axis=2,keepdims=True)-np.log(h.shape[2])
    shape=h-center
    out=np.concatenate((shape,np.broadcast_to(center,h.shape)),axis=1)
    return out.transpose(0,2,1)


def matched(x,b,n,p):
    positive,foreign=[],[]
    for j in range(5):
        ref=views.fit(np.delete(x[:b],j,axis=1))
        out=score_vector(ref,x[:n,j])
        positive.append(out[np.arange(b),np.arange(b)])
        foreign.append(out[np.arange(b,n),p[:,j]])
    return np.concatenate(positive),np.stack(foreign,axis=1).reshape(-1,10)


def fit(positive,negative,event):
    # One pooled device-equivalent of prior mass stabilizes sparse exposure groups.
    m=positive.mean(0)
    S=np.cov(positive.T,ddof=0)
    d=negative.shape[1]
    centers=[]
    weights=[]
    details=[]
    for case in (np.ones(len(negative),bool),event,~event):
        coeff=case.astype(float)+5./len(negative)
        coeff/=coeff.sum()
        a=coeff@negative
        z=negative-a
        V=.5*(S+(z.T*coeff)@z)
        lam=d/(d+1.+case.sum()/5.)
        cov=(1.-lam)*V+lam*np.diag(V.diagonal().clip(1.e-8))
        w=np.linalg.solve(cov,m-a)
        centers.append(.5*(m+a))
        weights.append(w)
        details.append(dict(count=int(case.sum()),shrinkage=float(lam),
                        separation=float(w@(m-a)),weight_norm=float(np.linalg.norm(w))))
    return (np.stack(centers),np.stack(weights)),details


def calibrate(values,error,picks,exposure):
    n=len(values)
    validate(picks,n)
    require(exposure.shape==picks.shape and np.isfinite(exposure).all(),"Wrong enrollment exposure")
    states,base=guard.calibrate(values,error)
    positive,negative,heads,logs=[],[],[],[]
    for b,end in zip(STAGES,STAGES[1:]):
        if end>n:
            break
        sl=slice(5*(b-6),5*(end-6))
        pos,neg=matched(values,b,end,picks[sl].reshape(-1,5))
        positive.append(pos)
        negative.append(neg)
        admitted=exposure[:sl.stop]>=0.
        coeff,details=fit(np.concatenate(positive),np.concatenate(negative),admitted)
        latest,_=fit(pos,neg,exposure[sl]>=0.)
        reference=views.fit(values[:end])
        heads.append((reference,coeff,latest))
        logs.append(dict(old=b,n=end,count=len(neg),admitted=int((exposure[sl]>=0).sum()),
                    pool=len(admitted),hits=int(admitted.sum()),groups=details))
    return (states,heads),dict(history=logs,stages=base["stages"])


def decision(z,coeff):
    center,w=coeff
    return z@w.T-(w*center).sum(1)


def consensus(a,b):
    return np.maximum(np.minimum(a,b),0.)+np.minimum(np.maximum(a,b),0.)


def amendments(states,heads,x):
    n=states[-1][0]
    adjust=np.zeros((len(x),n,7))
    for (b,*_),(stop,*_),(ref,family,latest) in zip(states[:-1],states[1:],heads,strict=True):
        z=score_vector(ref,x)
        pooled,yes,no=np.moveaxis(decision(z,family),2,0)
        robust=consensus(yes,no)
        recent=decision(z,latest)[:,:,1:]
        add=np.stack((robust,pooled,yes,no,consensus(recent[:,:,0],recent[:,:,1])),axis=2)
        adjust[:,b:stop,:5]=add[:,b:]
        adjust[:,:stop,5]=robust
        adjust[:,:b,6]=np.minimum(adjust[:,:b,6],robust[:,:b])
    return adjust


def scores(model,x,e):
    states,heads=model
    g=guard.scores(states,x,e)[:,:,0]
    r,pooled,yes,no,rec,live,penalty=np.moveaxis(amendments(states,heads,x),2,0)
    return np.stack((g+r,g,g+pooled,g+yes,g+no,g+.5*(yes+no),g+rec,g+live,
                     g+np.minimum(0.,r),g+np.maximum(0.,r),g+r+penalty,r,pooled,yes,no,live),axis=2)


class Bank:
    def __init__(self):
        self.names=self.ids=()
        self.space=None
        self.values=np.empty((0,5,WIDTH))
        self.errors=np.empty((0,5,AUX))
        self.picks=np.empty(0,dtype=np.int64)
        self.exposure=np.empty(0)

    def register(self,iq,names,ids,*,space,proposals=None,prior=None):
        old=len(self.names)
        names,ids=tuple(names),tuple(ids)
        n=old+len(names)
        require(n in STAGES and (0,6,11,16)[STAGES.index(n)]==old and space and
                self.space in (None,space) and len(set(self.names+names))==n and
                len(ids)==len(iq)==5*len(names) and len(set(self.ids+ids))==5*n,
                "Expected next 5-shot support block")
        if old:
            require(isinstance(proposals,np.ndarray) and proposals.dtype.kind in "iu" and
                    proposals.shape==(len(iq),) and (proposals>=0).all() and (proposals<old).all(),
                    "Need exactly the old gallery decisions on the incoming block")
            picks=np.r_[self.picks,proposals.astype(np.int64)]
        else:
            require(prior is None and proposals is None,"Initial registration has no previous decisions")
            picks=self.picks
        x,e=measure(iq)
        exposure=self.exposure
        if old:
            require(isinstance(prior,np.ndarray) and prior.shape==(len(iq),) and np.isfinite(prior).all(),
                    "Need the previous frozen base margin on each incoming packet")
            amendment=guard.scores(self.model[0],x,e)[np.arange(len(iq)),proposals,0]
            exposure=np.r_[self.exposure,combine(prior,amendment)]
        values=np.concatenate((self.values,x.reshape(-1,5,WIDTH)))
        errors=np.concatenate((self.errors,e.reshape(-1,5,AUX)))
        model,info=calibrate(values,errors,picks,exposure)
        self.values,self.errors,self.picks=values,errors,picks
        self.model,self.space,self.exposure=model,space,exposure
        self.names+=names
        self.ids+=ids
        return info

    def save(self,file):
        with file.open("xb") as stream:
            np.savez(stream,version=VERSION,space=self.space,names=self.names,ids=self.ids,
                     values=self.values,errors=self.errors,picks=self.picks,exposure=self.exposure)

    @classmethod
    def load(cls,file,names,ids,*,space):
        n=len(names)
        with np.load(file,allow_pickle=False) as z:
            x,e,p,m=z["values"],z["errors"],z["picks"],z["exposure"]
            require(str(z["version"])==VERSION and space and space==str(z["space"]) and
                    tuple(names)==tuple(z["names"]) and tuple(ids)==tuple(z["ids"]) and
                    len(set(names))==n and len(set(ids))==len(ids)==5*n and
                    x.shape==(n,5,WIDTH) and e.shape==(n,5,AUX) and np.isfinite(x).all()
                    and np.isfinite(e).all(),"Stale nomination evidence")
        obj=cls()
        obj.model=calibrate(x,e,p,m)[0]
        obj.exposure=m
        obj.values,obj.errors,obj.picks=x,e,p
        obj.names,obj.ids,obj.space=tuple(names),tuple(ids),space
        return obj

    def verify(self,iq,name,margin,*,space,method=PRIMARY):
        require(space and space==self.space and name in self.names and method in METHODS
                and iq.shape==INPUT and np.isfinite(margin),"Wrong observation, rule or name")
        r=scores(self.model,*measure(iq[None]))[0,self.names.index(name),METHODS.index(method)]
        result=float(combine(margin,r))
        return dict(candidate=name,accepted=result>=0,output=name if result>=0 else None,margin=result)
