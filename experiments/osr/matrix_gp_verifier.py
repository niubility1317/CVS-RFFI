"""Complex matrix-normal field prediction with a learned posterior over output covariance."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln,logsumexp
from experiments.pamf_phase2_practical.io import require
from . import field_gp_verifier as gp
from .field_gp_verifier import observed,measure,WIDTH,AUX,combine

VERSION="osr-matrix-gp-temporal-v1"
METHODS=("student","classic","plug","diagonal","spherical","real","fixed","equal_variance",
         "correction","tail","relative","sum","positive","negative")
PRIMARY="student"


def concentration(S,n):
    """Empirical Bayes concentration of a complex inverse-Wishart prior, E[R]=I."""
    d=len(S)
    lam=np.linalg.eigvalsh(S).clip(0.)
    def objective(logk):
        k=np.exp(logk)
        df0=d+k
        j=df0-np.arange(d)
        return float((df0+n)*np.log(lam+k).sum()-d*df0*logk-
                     (gammaln(j+n)-gammaln(j)).sum())
    grid=np.linspace(-np.log(d),2.*np.log(d),25)
    i=int(np.argmin([objective(t) for t in grid]))
    res=minimize_scalar(objective,method="bounded",bounds=(grid[max(i-1,0)],grid[min(i+1,len(grid)-1)]))
    require(res.success,"Temporal concentration fit failed")
    scale=min((grid[i],res.x),key=objective)
    return float(np.exp(scale)),dict(fixed=objective(np.log(d)),estimated=objective(scale))


def parameters(x,e,k):
    h,y=observed(x)
    head,info=gp.fit(gp.components(h,e,k),y,gp.SETTINGS["hierarchy"],k)
    S=y.conj().T@head[1]@y
    return h,head,.5*(S+S.conj().T),info


def matrices(S,k,n):
    d=len(S)
    theta=S+k*np.eye(d)
    cov=theta/(k+n)
    fixed=(S+d*np.eye(d))/(n+d)
    return cov,np.diag(cov.diagonal()),np.eye(d),cov.real,fixed


def calibrate(values,error):
    n,k=values.shape[:2]
    h,head,S,info=parameters(values.reshape(-1,WIDTH),error.reshape(-1,AUX),k)
    scale,fit=concentration(S,len(h))
    covs=matrices(S,scale,len(h))
    precision=[np.linalg.inv(C) for C in covs]
    cov=covs[0]
    effective=float(cov.trace().real**2/(abs(cov)**2).sum())
    off=float(1.-(abs(cov.diagonal())**2).sum()/(abs(cov)**2).sum())
    return (h,head,precision,scale),dict(calibration=info,kappa=scale,objective=fit,rank=effective,
                off_diagonal=off,trace=float(cov.trace().real))


def distance(obs,P):
    # Each residual is a complex row; the sufficient scatter is Y^H K^{-1} Y.
    return ((obs@P)*obs.conj()).sum(-1).real.clip(0.)


def predictive(e0,ej,v0,vj,P,mass,*,gaussian=False):
    d=e0.shape[-1]
    def radial(x):
        if gaussian:
            return x/d
        return (mass+d+1.)/d*np.log1p(x/mass)
    base=radial(distance(e0,P)/v0)
    named=radial(distance(ej,P)/vj)
    return np.log(v0[:,None]/vj)+base[:,None]-named


def scores(model,x,error):
    h,head,inv,k=model
    q,y=observed(x)
    a,b,u,v=gp.innovations(head,gp.kernel(q,h),y,error)
    args=(a,b,u,v)
    full,diag,sphere,real,fixed=inv
    mass=k+len(h)
    student=predictive(*args,full,mass)
    classic=predictive(*args,sphere,mass,gaussian=True)
    plug=predictive(*args,full,mass,gaussian=True)
    other=[predictive(*args,P,mass) for P in (diag,sphere,real)]
    fixed_score=predictive(*args,fixed,len(h)+len(full))
    shared=predictive(a,b,u,u[:,None],full,mass)
    relative=student-(logsumexp(56.*student,axis=1,keepdims=True)-np.log(student.shape[1]))/56.
    result=np.stack((student,classic,plug,*other,fixed_score,shared,student-classic,
                    student-plug,relative,student*56.,np.maximum(student,0.),np.minimum(student,0.)),axis=-1)
    require(np.isfinite(result).all(),"Nonfinite matrix predictive evidence")
    return result


class Bank:
    """Retain only the sufficient input measurements of registered devices."""
    def __init__(self):
        self.names=self.ids=()
        self.values=np.empty((0,5,WIDTH))
        self.errors=np.empty((0,5,AUX))
        self.space=None

    def register(self,iq,names,ids,*,space):
        names,ids=tuple(names),tuple(ids)
        n=len(self.names)+len(names)
        require(space and self.space in (None,space) and names and n>=3 and
                len(set(self.names+names))==n and len(ids)==len(iq)==5*len(names)
                and len(set(self.ids+ids))==5*n,"Wrong enrollment or stale observations")
        x,e=measure(iq)
        values=np.concatenate((self.values,x.reshape(-1,5,WIDTH)))
        errors=np.concatenate((self.errors,e.reshape(-1,5,AUX)))
        model,info=calibrate(values,errors)
        self.values,self.errors,self.model=values,errors,model
        self.names+=names
        self.ids+=ids
        self.space=space
        return info

    def save(self,file):
        with file.open("xb") as stream:
            np.savez(stream,version=VERSION,space=self.space,names=self.names,ids=self.ids,
                     values=self.values,errors=self.errors)

    @classmethod
    def load(cls,file,names,ids,*,space):
        n=len(names)
        with np.load(file,allow_pickle=False) as z:
            x,e=z["values"],z["errors"]
            require(str(z["version"])==VERSION and space and space==str(z["space"]) and n>=3 and
                    tuple(names)==tuple(z["names"]) and tuple(ids)==tuple(z["ids"]) and
                    len(set(names))==n and len(set(ids))==len(ids)==5*n and
                    x.shape==(n,5,WIDTH) and e.shape==(n,5,AUX) and np.isfinite(x).all()
                    and np.isfinite(e).all(),"Stale support measurement state")
        obj=cls()
        obj.model=calibrate(x,e)[0]
        obj.values,obj.errors=x,e
        obj.names,obj.ids,obj.space=tuple(names),tuple(ids),space
        return obj

    def verify(self,iq,name,margin,*,space,method=PRIMARY):
        require(space and space==self.space and name in self.names and method in METHODS
                and iq.shape==(2,256) and np.isfinite(margin),"Wrong observation, rule or name")
        r=scores(self.model,*measure(iq[None]))[0,self.names.index(name),METHODS.index(method)]
        result=float(combine(margin,r))
        return dict(candidate=name,accepted=result>=0,output=name if result>=0 else None,margin=result)
