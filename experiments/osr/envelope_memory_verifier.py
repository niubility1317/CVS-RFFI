"""Known-input memory response on a single WiSig preamble, with channel nuisance projection."""
import numpy as np
from experiments.pamf_phase2_practical.io import require
from .preamble import align
from .oscillator_verifier import combine
from .tangent import ideal

VERSION="osr-short-long-memory-v1"
METHODS=("lag","lead","static","image","lag1","lag2","lag4","dynamic","all","marginal",
         "equal_lag","equal_lead","equal_static","equal_all","equal_marginal")
PRIMARY="lag"
WIDTH,AUX=22,11
LAGS=np.arange(-5,6)
MEMORY=(0,1,2,4,-1,-2,-4)
TAIL=np.arange(210,250)
WEIGHT=np.r_[np.full(20,np.sqrt(8.)),np.ones(len(TAIL))]


def fields(t,long):
    # Oversample the nominal waveform before forming products and restricting to the occupied band.
    s=ideal(np.arange(320)/4.,long)
    tones=np.arange(-26,27)
    phi=np.exp(2j*np.pi/80.*t[...,None]*tones)
    lines=[ideal(t,long),ideal(t,long).conj()]
    for lag in MEMORY:
        d=s*abs(np.roll(s,4*lag))**2
        lines.append(phi@(np.fft.fft(d)[tones]/len(d)))
    return np.stack(lines,axis=0)


def design():
    sh=fields(np.arange(20)[:,None]-LAGS,False)
    lo=fields(TAIL[:,None]-LAGS,True)
    return np.concatenate((sh,lo),axis=1)*WEIGHT[None,:,None]


DESIGN=design()
X=DESIGN[0]
PROJECT=np.eye(len(X))-X@np.linalg.pinv(X)
CHANNEL=np.linalg.pinv(X,rcond=.05)
TEMPLATES=PROJECT@DESIGN[1:]


def perpendicular(A,Z):
    # Remove the same nuisance columns from data and template, even for dependent columns.
    return Z-A@(np.linalg.pinv(A,rcond=1.e-9)@Z)


def residual_design(y):
    h=y@CHANNEL.T
    relative=h@X.T
    relative[:,:20]=0.
    nuisance=(relative@PROJECT.T)[:,:,None]
    residual=(y@PROJECT.T)[:,:,None]
    D=np.einsum("bqk,ik->iqb",TEMPLATES,h,optimize=True)
    Z=perpendicular(nuisance,np.concatenate((residual,D),axis=2))
    return Z[:,:,:1],Z[:,:,1:]


def coefficients(r,D):
    B=np.linalg.pinv(D,rcond=1.e-9)
    v=B@r
    noise=(abs(r-D@v)**2).sum((1,2))/(len(X)-len(LAGS)-1-D.shape[2])
    variance=(abs(B)**2).sum(2)
    # Matched one-lag readouts after only the image and memoryless cubic terms are removed.
    p=perpendicular(D[:,:,:2],np.concatenate((r,D[:,:,2:5]),axis=2))
    A=p[:,:,1:]
    den=(abs(A)**2).sum(1)
    require((den>1.e-14).all() and (variance>1.e-14).all(),"Unobservable envelope direction")
    simple=(p[:,:,:1]*A.conj()).sum(1)/den
    c=np.column_stack((v[:,:,0],simple))
    e=np.column_stack((variance,1./den))*np.maximum(noise,1.e-12)[:,None]
    require(np.isfinite(c).all() and np.isfinite(e).all(),"Nonfinite memory coefficients")
    return np.column_stack((c.real,c.imag)),e,np.maximum(noise,1.e-12)


def decompose(y):
    return coefficients(*residual_design(y))[:2]


def observations(iq):
    require(iq.ndim==3 and iq.shape[1:]==(2,256) and np.isfinite(iq).all(),"Expected one aligned WiSig packet")
    wave,_=align(iq)
    short=wave[:,20:180].reshape(-1,8,20).mean(1)
    return np.column_stack((short,wave[:,TAIL]))*WEIGHT


def measure(iq):
    return decompose(observations(iq))


def complex_coefficients(x):
    return x[...,:AUX]+1j*x[...,AUX:]


def fit(z,e,variable):
    within=np.maximum(z.var(1,ddof=1).mean(0),1.e-12)
    floor=np.maximum(within-e.mean((0,1)),1.e-12) if variable else within
    weight=1./(floor+e) if variable else np.ones_like(e)/floor
    uncertainty=1./weight.sum(1)
    means=(z*weight).sum(1)*uncertainty
    mu=means.mean(0)
    between=np.maximum(means.var(0,ddof=1)-uncertainty.mean(0),0.)
    gain=between/(between+uncertainty)
    return mu,mu+gain*(means-mu),floor,between,gain*uncertainty


def calibrate(values,error):
    z=complex_coefficients(values)
    live=fit(z,error,True)
    fixed=fit(z,error,False)
    return (live,fixed),dict(floor=live[2].tolist(),between=live[3].tolist(),
         within=fixed[2].tolist(),pooled_between=fixed[3].tolist(),measurement=error.mean((0,1)).tolist(),
         measurement_median=np.median(error,axis=(0,1)).tolist())


def predict(head,z,e):
    mu,means,floor,between,extra=head
    s=floor+e
    a=s[:,None,:]+extra
    b=s+between
    d=abs(z[:,None,:]-means)**2/a
    r=abs(z-mu)**2/b
    # Complex Student t4. a,b denote total complex variances, half in each real coordinate.
    return np.log(b[:,None,:]/a)+3.*(np.log1p(r)[:,None,:]-np.log1p(d))


def scores(model,x,error):
    live,fixed=model
    z=complex_coefficients(x)
    a=predict(live,z,error)
    f=predict(fixed,z,np.zeros_like(error))
    avg=lambda z,i,j:z[:,:,i:j].mean(2)
    result=np.stack((avg(a,2,5),avg(a,5,8),a[:,:,1],a[:,:,0],a[:,:,2],a[:,:,3],a[:,:,4],
                     avg(a,2,8),avg(a,0,8),avg(a,8,11),avg(f,2,5),avg(f,5,8),f[:,:,1],
                     avg(f,0,8),avg(f,8,11)),axis=2)
    require(np.isfinite(result).all(),"Nonfinite memory evidence")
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
