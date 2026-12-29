"""Normalized projections of unpredicted response onto the change implied by a candidate."""
import numpy as np
from experiments.pamf_phase2_practical.io import require
from . import field_gp_verifier as gp,matrix_gp_verifier as matrix
from .field_gp_verifier import WIDTH,AUX,combine,measure,observed
from .orbit_covariance_verifier import validate,STAGES

VERSION="osr-field-innovation-contrast-v1"
FIELDS=("signed","plain","free","absolute","norm","energy","variance","amplitude")
METHODS=("selected","ordinary","signed","plain","free","absolute","norm","energy","variance","amplitude",
         "classic","common","normal","negative","positive")
PRIMARY="selected"


def fit(x,e):
    n,k=x.shape[:2]
    h,head,S,_=matrix.parameters(x.reshape(-1,WIDTH),e.reshape(-1,AUX),k)
    kappa,_=matrix.concentration(S,len(h))
    cov=matrix.matrices(S,kappa,len(h))[0]
    return h,head,np.linalg.inv(cov)


def projection(r,d,P):
    # r is the common forecast residual, d the identity-specific change in the conditional mean.
    u=r@P
    cross=(u[:,None,:]*d.conj()).sum(2)
    power=(u*r.conj()).sum(1).real[:,None].clip(1.e-16)
    size=((d@P)*d.conj()).sum(2).real.clip(1.e-16)
    c=cross/np.sqrt(power*size)
    cosine=c.real.clip(-1.,1.)
    t=cosine*np.sqrt((2*r.shape[1]-1)/np.maximum(1.-cosine**2,1.e-12))
    return t,cosine,abs(c),np.sqrt(size/power)


def geometry(model,x,e):
    h,head,G=model
    q,y=observed(x)
    r,err,u,v=gp.innovations(head,gp.kernel(q,h),y,e)
    d=r[:,None]-err
    t,c,phase,ratio=projection(r,d,G)
    ordinary=projection(r,d,np.eye(y.shape[1]))[0]
    absolute=projection(y,y[:,None]-err,G)[0]
    U=(abs(r)**2).mean(1)[:,None]
    V=(abs(err)**2).mean(2)
    coherent=(U-V)/u[:,None]
    base=np.log(u[:,None]/v)+U/u[:,None]-V/v
    features=np.stack((t,ordinary,phase,absolute,c,coherent,np.log(u[:,None]/v),np.log(ratio)),axis=2)
    require(np.isfinite(features).all(),"Invalid directional projection")
    return features,base


def calibration(positive,negative):
    mu=positive.mean(0)
    alt=negative.mean(0)
    spread=.5*(positive.var(0,ddof=1)+negative.var(0,ddof=1))
    return np.stack((mu,alt,np.maximum(spread,1.e-10)))


def likelihood(data,params,gaussian=False):
    a,b,v=params
    da=(data-a)**2/v
    db=(data-b)**2/v
    if gaussian:
        return .5*(db-da)
    return 2.5*(np.log1p(.5*db)-np.log1p(.5*da))


def calibrate(values,error,picks):
    n=len(values)
    validate(picks,n)
    pos,random,external,history=[],[],[],[]
    for j in range(5):
        previous=fit(np.delete(values,j,axis=1),np.delete(error,j,axis=1))
        scores,_=geometry(previous,values[:,j],error[:,j])
        pos.append(scores[np.arange(n),np.arange(n)])
        random.append(scores[~np.eye(n,dtype=bool)])
    positive=np.concatenate(pos)
    ordinary=calibration(positive,np.concatenate(random))
    for old,size in zip(STAGES,STAGES[1:]):
        if size>n:
            break
        z=fit(values[:old],error[:old])
        u,_=geometry(z,values[old:size].reshape(-1,WIDTH),error[old:size].reshape(-1,AUX))
        names=picks[5*(old-6):5*(size-6)]
        chosen=u[np.arange(len(u)),names]
        history.append(dict(n=size,old=old,selected=chosen.mean(0).tolist(),average=u.mean((0,1)).tolist()))
        external.append(chosen)
    if external:
        selected=calibration(positive,np.concatenate(external))
    else:
        selected=ordinary.copy()
        selected[1]=selected[0]
    return (fit(values,error),selected,ordinary),dict(fields=FIELDS,history=history,
              selected=selected.tolist(),ordinary=ordinary.tolist(),devices=n-6)


def scores(model,x,error):
    gp_model,params,random=model
    z,base=geometry(gp_model,x,error)
    a=likelihood(z,params)
    choice=a[:,:,0]
    gaussian=likelihood(z,params,True)[:,:,0]
    result=np.stack((choice,likelihood(z,random)[:,:,0],z[:,:,0],*(a[:,:,k] for k in range(1,len(FIELDS))),
                    base,z[:,:,5],gaussian,np.minimum(choice,0.),np.maximum(choice,0.)),axis=2)
    require(np.isfinite(result).all(),"Invalid calibrated innovation")
    return result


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
                and iq.shape==(2,256) and np.isfinite(margin),"Wrong observation, rule or name")
        r=scores(self.model,*measure(iq[None]))[0,self.names.index(name),METHODS.index(method)]
        result=float(combine(margin,r))
        return dict(candidate=name,accepted=result>=0,output=name if result>=0 else None,margin=result)
