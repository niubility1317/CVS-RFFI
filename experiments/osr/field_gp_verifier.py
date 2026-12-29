"""Conditional transfer from short pilots to the observed long field, shared and per device."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from experiments.pamf_phase2_practical.io import require
from . import finite_field_verifier as finite
from .finite_field_verifier import measure,observed,combine,WIDTH,AUX

VERSION="osr-complex-field-gp-v1"
METHODS=("hierarchy","homogeneous","private","nonlinear","mixture","residual","fixed_prior",
         "common_error","fit_error","variance","relative","total","positive","negative","averaged")
PRIMARY="hierarchy"
SETTINGS={"hierarchy":(0,1,3,4),"homogeneous":(0,1,3),"private":(1,3,4),"nonlinear":(0,2,3,4),
          "mixture":(0,1,2,3,4),"residual":(0,1,3,4),"fixed_prior":(1,3,4)}


def prior(h,e,power):
    A=finite.A
    inv=np.linalg.inv((A*power)@A.conj().T+finite.pilot.RATIO*e[:,0,None,None]*np.eye(12))
    cross=(finite.B*power)@A.conj().T
    return ((cross@inv)@h[...,None])[...,0]


def kernel(q,h):
    linear=q@h.conj().T/12.
    query=(abs(q)**2).mean(1)
    support=(abs(h)**2).mean(1)
    cubic=linear*(abs(linear)**2/np.maximum(query[:,None]*support,1.e-20))
    return linear,cubic,query


def components(h,e,k):
    linear,cubic,_=kernel(h,h)
    y=np.arange(len(h))//k
    same=y[:,None]==y
    return np.stack((linear,linear*same,cubic*same,np.eye(len(y)),np.diag(e[:,0])))


def objective(x,parts,S):
    matrices=np.exp(x[:,None,None])*parts
    covariance=matrices.sum(0)
    precision=np.linalg.inv(covariance)
    P=precision@S
    loss=.5*x@x+np.linalg.slogdet(covariance)[1]+np.trace(P).real
    derivative=precision-P@precision
    grad=x+np.einsum("ij,kji->k",derivative,matrices).real
    return float(loss),grad


def fit(parts,y,indices,k):
    basis=parts[list(indices)]
    S=y@y.conj().T/y.shape[1]
    ref=max(np.trace(S).real/len(y),1.e-8)
    size=ref/np.maximum(basis.diagonal(axis1=1,axis2=2).real.mean(1),1.e-9)
    B=basis*size[:,None,None]
    result=minimize(objective,np.zeros(len(indices)),args=(B,S),method="L-BFGS-B",jac=True,
                    bounds=[(-12.,12.)]*len(indices))
    require(result.success and np.isfinite(result.fun),"Failed to estimate conditional transfer variance")
    coef=np.zeros(5)
    coef[list(indices)]=np.exp(result.x)*size
    covariance=np.einsum("b,bij->ij",coef,parts)
    P=np.linalg.inv(covariance)
    n=len(y)//k
    offsets=np.arange(n)[:,None]*k+np.arange(k)
    blocks=P[offsets[:,:,None],offsets[:,None,:]]
    return (coef,P,P@y,blocks),dict(coefficients=coef.tolist(),iterations=int(result.nit),
                            before=objective(np.zeros(len(indices)),B,S)[0],after=float(result.fun))


def calibrate(values,error):
    n,k=values.shape[:2]
    h,y=observed(values.reshape(-1,WIDTH))
    e=error.reshape(-1,AUX)
    power=finite.profile(h,e[:,0],n,False)
    diff=y-prior(h,e,power)
    parts=components(h,e,k)
    heads,rows={},[]
    for name,indices in SETTINGS.items():
        residual=name in ("residual","fixed_prior")
        heads[name],info=fit(parts,diff if residual else y,indices,k)
        rows.append(dict(mode=name,**info))
    return (h,power,heads),dict(power=power.tolist(),models=rows)


def innovations(model,K,y,e):
    """Exact block expansion of v - k P k*, without a dense solve per proposed name."""
    (a,b,c,d,f),P,W,blocks=model
    linear,cubic,power=K
    v=(a+b+c)*power+d+f*e[:,0]
    shared=a*linear
    unique=b*linear+c*cubic
    n,k=blocks.shape[:2]
    S=shared@P
    prior_mean=shared@W
    prior_var=v-np.sum(S*shared.conj(),axis=1).real
    D=unique.reshape(-1,n,k)
    cross=2.*np.sum(S.reshape(-1,n,k)*D.conj(),axis=2).real
    local=np.einsum("bnk,nkl,bnl->bn",D,blocks,D.conj(),optimize=True).real
    var=prior_var[:,None]-cross-local
    require((var>0).all() and (prior_var>0).all(),"Undetermined conditional variance")
    expected=prior_mean[:,None]+np.einsum("bnk,nkl->bnl",D,W.reshape(n,k,-1))
    return y-prior_mean,y[:,None]-expected,prior_var,var


def conditional(model,K,y,e):
    prior,named,prior_var,var=innovations(model,K,y,e)
    unknown=(abs(prior)**2).mean(1)
    known=(abs(named)**2).mean(2)
    delta=unknown[:,None]/prior_var[:,None]-known/var
    scale=np.log(prior_var[:,None]/var)
    return delta+scale,delta,scale,unknown,known,prior_var,var


def scores(model,x,error):
    h,power,heads=model
    q,y=observed(x)
    resid=y-prior(q,error,power)
    K=kernel(q,h)
    main,fit_error,variance,_,_,_,_=conditional(heads["hierarchy"],K,y,error)
    results=[main]
    for name,head in heads.items():
        if name!="hierarchy":
            results.append(conditional(head,K,resid if name in ("residual","fixed_prior") else y,error)[0])
    relative=main-(logsumexp(y.shape[1]*main,axis=1,keepdims=True)-np.log(main.shape[1]))/y.shape[1]
    result=np.stack((*results,main-results[2],fit_error,variance,relative,main*y.shape[1],
                     np.maximum(main,0.),np.minimum(main,0.),.5*(main+results[5])),axis=2)
    require(np.isfinite(result).all(),"Nonfinite conditional transfer")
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
