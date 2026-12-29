"""Estimate selection on apparent frequency from incoming, not yet registered devices."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp,softmax
from experiments.pamf_phase2_practical.io import require
from . import carrier_verifier as freq
from .oscillator_verifier import measure,combine

VERSION="osr-carrier-nomination-v1"
METHODS=("conditional","joint","true_only","foreign_only","unit","relative","calibrated",
         "absolute","negative","nomination","unselected","discount")
PRIMARY="conditional"
STAGES=(6,11,16,26)


def fit_scale(trials,prior):
    """Five correlated observations per device have the weight of one enrollment."""
    if not trials:
        return float(prior)
    def gradient(theta):
        g=theta-prior
        for z,idx in trials:
            d=z-z[np.arange(len(z)),idx,None]
            g+=(d*softmax(theta*d,axis=1)).sum()/5.
        return g
    # The derivative of the log normalizer is bounded by the observed score range.
    width=1.+sum(float(np.ptp(z,axis=1).sum())/5. for z,_ in trials)
    return float(brentq(gradient,prior-width,prior+width))


def centered(z,t):
    a=t*z
    return a-logsumexp(a,axis=1,keepdims=True)+np.log(a.shape[1])


def evaluate(trials,t):
    if not trials:
        return None
    return float(np.mean(np.concatenate([centered(z,t)[np.arange(len(z)),idx] for z,idx in trials])))


def gallery(x,e):
    return freq.posterior(x,e,freq.fit_noise(x,e)[0])


def calibrate(values,error,picks):
    x,e=values[:,:,0],error[:,:,0,0]
    n=len(x)
    require(n in STAGES and picks.shape==(5*(n-6),) and picks.dtype.kind in "iu",
            "Wrong historical nomination shape")
    genuine,foreign=[],[]
    for i in range(5):
        head=gallery(np.delete(x,i,axis=1),np.delete(e,i,axis=1))
        L=freq.predictive(head,x[:,i],e[:,i])[0]
        genuine.append((L,np.arange(n)))
    history=[]
    for old,size in zip(STAGES,STAGES[1:]):
        if size>n:
            break
        names=picks[5*(old-6):5*(size-6)]
        require((names>=0).all() and (names<old).all(),"Nomination not in the earlier gallery")
        head=gallery(x[:old],e[:old])
        L=freq.predictive(head,x[old:size].reshape(-1),e[old:size].reshape(-1))[0]
        before=fit_scale(foreign,0.)
        history.append(dict(old=old,size=size,pre=before,pre_gain=evaluate([(L,names)],before),
                            unit_gain=evaluate([(L,names)],1.)))
        foreign.append((L,names))
    a,b=fit_scale(genuine,1.),fit_scale(foreign,0.)
    return (gallery(x,e),a,b),dict(genuine=a,selected=b,devices=n-6,history=history,
          genuine_gain=evaluate(genuine,a),unit_gain=evaluate(genuine,1.),
          incoming_gain=evaluate(foreign,b),incoming_unit=evaluate(foreign,1.))


def scores(model,x,error):
    head,a,b=model
    L=freq.predictive(head,x[:,0],error[:,0,0])[0]
    query=logsumexp(L,axis=1,keepdims=True)-np.log(L.shape[1])
    true,selected=centered(L,a),centered(L,b)
    conditional=true-selected
    results=np.stack((conditional,conditional+query,true,L-selected,L-query-selected,L-query,
                      true+query,L,np.minimum(0.,conditional),selected,query+np.zeros_like(L),
                      freq.discount(L)),axis=-1)
    require(np.isfinite(results).all(),"Invalid name-selection evidence")
    return results


class Bank(freq.Bank):
    version=VERSION
    methods=METHODS
    predictions=staticmethod(scores)

    def __init__(self):
        super().__init__()
        self.picks=np.empty(0,dtype=np.int64)

    def register(self,iq,names,ids,*,space,proposals=None):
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
            require(proposals is None,"Initial registration has no previous decisions")
            picks=self.picks
        x,e=measure(iq)
        values=np.concatenate((self.values,x.reshape(-1,5,2)))
        errors=np.concatenate((self.errors,e.reshape(-1,5,2,2)))
        model,info=calibrate(values,errors,picks)
        self.values,self.errors,self.picks=values,errors,picks
        self.model,self.space=model,space
        self.names+=names
        self.ids+=ids
        return info

    def save(self,file):
        with file.open("xb") as stream:
            np.savez(stream,version=VERSION,space=self.space,names=self.names,ids=self.ids,
                     values=self.values,errors=self.errors,picks=self.picks)

    @classmethod
    def load(cls,file,names,ids,*,space):
        n=len(names)
        with np.load(file,allow_pickle=False) as z:
            x,e,p=z["values"],z["errors"],z["picks"]
            require(str(z["version"])==VERSION and space and space==str(z["space"]) and
                    tuple(names)==tuple(z["names"]) and tuple(ids)==tuple(z["ids"]) and
                    len(set(names))==n and len(set(ids))==len(ids)==5*n and
                    x.shape==(n,5,2) and e.shape==(n,5,2,2) and np.isfinite(x).all()
                    and np.isfinite(e).all(),"Stale carrier nomination state")
        obj=cls()
        obj.model=calibrate(x,e,p)[0]
        obj.values,obj.errors,obj.picks=x,e,p
        obj.names,obj.ids,obj.space=tuple(names),tuple(ids),space
        return obj

    def verify(self,iq,name,margin,*,space,method=PRIMARY):
        return super().verify(iq,name,margin,space=space,method=method)
