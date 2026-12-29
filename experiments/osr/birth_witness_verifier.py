"""Extra evidence for a name at enrollment, conditional on agreement in the library."""
import numpy as np
from experiments.pamf_phase2_practical.io import require
from . import protected_cohort_verifier as guard
from .association_verifier import WIDTH,AUX,INPUT,NATIVE,encode,measure,unit,combine,gallery
from .within_clock_verifier import clock_terms
from .orbit_covariance_verifier import validate,STAGES

VERSION="osr-conditional-birth-raw-c8-v1"
FIELDS=("conditional","local","impact","share")
METHODS=("conditional","guarded","local","impact","share","random","latest",
         "admit","veto","intersection","positive_base","split","residual","local_only",
         "impact_only","share_only")
PRIMARY="conditional"


def projection(x,y):
    """Covariance, variance and orthogonal residual for each name and each view."""
    a=x-x.mean(2,keepdims=True)
    b=y-y.mean(2,keepdims=True)
    d=(a*b[:,:,:,None]).sum(2)
    v=(a*a).sum(2)*(b*b).sum(2)[:,:,None]/(a.shape[2]-1)
    total=v.sum(1,keepdims=True)
    w=np.divide(v,total,out=np.zeros_like(v),where=total>0.)
    def standardized(numerator,variance):
        return np.divide(numerator,np.sqrt(variance.clip(0.)),out=np.zeros_like(numerator),where=variance>1.e-24)
    joint=d.sum(1,keepdims=True)
    r=standardized(d-w*joint,v*(1.-w))
    z=standardized(d,v)
    impact=standardized(d,total)
    return np.stack((r,z,impact,np.sqrt(w)),axis=2)


def observe(g,x,e):
    mean,v,f,err,extra=g
    q=unit(x[:,:NATIVE].reshape(-1,8,320)-mean)
    a=np.einsum("bwc,nkwc->bnkw",q,v,optimize=True)
    b=clock_terms(x,e,f,err,extra)[0]
    return projection(a,b)


def matched(values,error,b,n,names):
    """One previous gallery per slot, shared by true old and newly proposed devices."""
    positive,selected,random=[],[],[]
    for j in range(5):
        g=gallery(np.delete(values[:b],j,axis=1),np.delete(error[:b],j,axis=1))
        f=observe(g,values[:n,j],error[:n,j])
        positive.append(f[np.arange(b),np.arange(b)])
        new=f[b:]
        selected.append(new[np.arange(n-b),names[:,j]])
        random.append(new.reshape(-1,len(FIELDS),8))
    return tuple(np.concatenate(v) for v in (positive,selected,random))


def fit(pos,neg,n):
    a,b=pos.mean(0),neg.mean(0)
    lam=8./(8+n)
    w=[]
    for i,d in enumerate(a-b):
        S=.5*(np.cov(pos[:,i].T)+np.cov(neg[:,i].T))
        V=(1.-lam)*S+lam*np.diag(S.diagonal().clip(1.e-9))
        w.append(np.linalg.solve(V,d))
    return .5*(a+b),np.stack(w)


def calibrate(values,error,picks):
    validate(picks,len(values))
    states,info=guard.calibrate(values,error)
    past,logs,heads=[],[],[]
    for b,n in zip(STAGES,STAGES[1:]):
        if n>len(values):
            break
        selected=picks[5*(b-6):5*(n-6)].reshape(-1,5)
        new=matched(values,error,b,n,selected)
        past.append(new)
        pos,neg,all_names=[np.concatenate(group) for group in zip(*past)]
        current=fit(pos,neg,n-6)
        heads.append((current,fit(pos,all_names,n-6),fit(new[0],new[1],n-b)))
        logs.append(dict(n=n,old=b,positive_count=len(pos),negative_count=len(neg),
            positive=pos.mean(0).tolist(),negative=neg.mean(0).tolist(),all_names=all_names.mean(0).tolist(),
            separation=(current[1]*(pos.mean(0)-neg.mean(0))).sum(1).tolist(),
            weight_norm=np.linalg.norm(current[1],axis=1).tolist()))
    return (states,heads),dict(history=logs,fields=FIELDS,stages=info["stages"])


def extra(states,heads,x,e):
    # The initial gallery has no arrival evidence. Each later block uses its own birth gallery.
    result=np.zeros((len(x),states[-1][0],6))
    for (b,*_),(n,g,*_),coeffs in zip(states[:-1],states[1:],heads,strict=True):
        obs=observe(g,x,e)[:,b:n]
        current,random,latest=[((obs-center)*w).sum(3) for center,w in coeffs]
        result[:,b:n]=np.concatenate((current,random[:,:,:1],latest[:,:,:1]),axis=2)
    return result


def scores(model,x,e):
    states,heads=model
    g=guard.scores(states,x,e)[:,:,0]
    d=extra(states,heads,x,e)
    u,z,t,s,r,h=np.moveaxis(d,2,0)
    limit=np.minimum(g,u)
    limit[:,:6]=g[:,:6]
    return np.stack((g+u,g,g+z,g+t,g+s,g+r,g+h,g+np.maximum(u,0.),g+np.minimum(u,0.),
                    limit,np.maximum(g,0.)+u,g+np.where(u>0.,np.tanh(u),u),u,z,t,s),axis=2)


class Bank:
    def __init__(self):
        self.names=self.ids=()
        self.space=None
        self.values=np.empty((0,5,WIDTH))
        self.errors=np.empty((0,5,AUX))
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
        values=np.concatenate((self.values,x.reshape(-1,5,WIDTH)))
        errors=np.concatenate((self.errors,e.reshape(-1,5,AUX)))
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
                    x.shape==(n,5,WIDTH) and e.shape==(n,5,AUX) and np.isfinite(x).all()
                    and np.isfinite(e).all(),"Stale nomination evidence")
        obj=cls()
        obj.model=calibrate(x,e,p)[0]
        obj.values,obj.errors,obj.picks=x,e,p
        obj.names,obj.ids,obj.space=tuple(names),tuple(ids),space
        return obj

    def verify(self,iq,name,margin,*,space,method=PRIMARY):
        require(space and space==self.space and name in self.names and method in METHODS
                and iq.shape==INPUT and np.isfinite(margin),"Wrong observation, rule or name")
        r=scores(self.model,*measure(iq[None]))[0,self.names.index(name),METHODS.index(method)]
        result=float(combine(margin,r))
        return dict(candidate=name,accepted=result>=0,output=name if result>=0 else None,margin=result)
