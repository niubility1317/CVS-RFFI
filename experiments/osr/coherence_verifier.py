"""Estimate common phase and amplitude variability orthogonal to constant offset and rate."""
import numpy as np
from experiments.pamf_phase2_practical.io import require
from .preamble import align
from .oscillator_verifier import TONES,combine

VERSION="osr-stf-common-residual-v1"
WIDTH,AUX=18,2
METHODS=("phase","amplitude","contrast","power","signed_phase","signed_amplitude","phase_slow","phase_fast",
         "raw_phase","raw_amplitude","raw_contrast","raw_signed","quality","joint","combined")
PRIMARY="phase"


def basis():
    # Temporal modes of integrated white fluctuations after removing level and slope.
    t=np.arange(8,dtype=float)
    D=np.stack((np.ones_like(t),t),axis=1)
    P=np.eye(8)-D@np.linalg.pinv(D)
    K=np.minimum.outer(t,t)
    U=np.linalg.eigh(P@K@P.T)[1][:,::-1][:,:6]
    return U*np.sign(U[0])


MODES=basis()


def summarize(y):
    h=y.mean(1)
    h2=(abs(h)**2).sum(1)
    require((h2>1.e-12).all(),"No usable short-field mean")
    axis=h/np.sqrt(h2[:,None])
    y=MODES.T@y
    common=(y*axis[:,None].conj()).sum(2)
    offaxis=(abs(y-common[:,:,None]*axis[:,None])**2).sum(2)
    # Under circular white noise each of the 22 orthogonal real dimensions is a control.
    noise=np.maximum(offaxis/22.,1.e-12*h2[:,None])
    def pool(a):
        return np.column_stack((a[:,:2].mean(1),a[:,2:].mean(1)))
    level=pool(noise)
    prior=h2[:,None]
    def ratio(u):
        return np.log((pool(u**2)+1.e-12*prior)/level)
    phase,amplitude=ratio(common.imag),ratio(common.real)
    q=np.log(level/prior)
    signed=common/np.sqrt(noise)
    x=np.column_stack((phase,amplitude,phase-amplitude,np.arcsinh(signed.imag),np.arcsinh(signed.real)))
    require(np.isfinite(x).all() and np.isfinite(q).all(),"Invalid common mode")
    return x,q


def measure(iq):
    require(iq.ndim==3 and iq.shape[1:]==(2,256) and np.isfinite(iq).all(),"Expected 2 x 256 observations")
    wave,_=align(iq)
    y=np.fft.fft(wave[:,20:180].reshape(-1,8,20),axis=2,norm="ortho")[:,:,TONES]
    return summarize(y)


def nuisance(x,q):
    # Estimate nuisance response within identities. A single device caps ridge precision.
    dx=(x-x.mean(1,keepdims=True)).reshape(-1,x.shape[2])
    dq=(q-q.mean(1,keepdims=True)).reshape(-1,q.shape[2])
    gram=dq.T@dq
    return np.linalg.solve(gram+np.diag(np.maximum(np.diag(gram)/len(x),1.e-10)),dq.T@dx)


def fit_groups(x):
    k=x.shape[1]
    means=x.mean(1)
    mean=means.mean(0)
    w=np.maximum(x.var(1,ddof=1).mean(0),1.e-10)
    b=np.maximum(means.var(0,ddof=1)-w/k,0.)
    g=b/(b+w/k)
    return mean,mean+g*(means-mean),w*(1.+g/k),w+b,b/(b+w)


def evidence(model,x):
    mean,centers,v,base,_=model
    a=(x[:,None,:]-centers)**2/v
    b=(x-mean)**2/base
    return .5*np.log(base/v)+2.5*(np.log1p(.5*b)[:,None,:]-np.log1p(.5*a))


def calibrate(x,q):
    coef=nuisance(x,q)
    adj,raw,noise=fit_groups(x-q@coef),fit_groups(x),fit_groups(q)
    return (coef,adj,raw,noise),dict(coefficients=coef.tolist(),raw_fraction=raw[-1].tolist(),
               adjusted_fraction=adj[-1].tolist(),quality_fraction=noise[-1].tolist())


def scores(model,x,q):
    coef,adj,raw,noise=model
    a=evidence(adj,x-q@coef)
    b=evidence(raw,x)
    quality=evidence(noise,q).mean(2)
    phase,amp,contrast,sp,sa=[a[:,:,i:j].mean(2) for i,j in ((0,2),(2,4),(4,6),(6,12),(12,18))]
    rp,ra,rc,rs=[b[:,:,i:j].mean(2) for i,j in ((0,2),(2,4),(4,6),(6,12))]
    result=np.stack((phase,amp,contrast,.5*(phase+amp),sp,sa,a[:,:,0],a[:,:,1],rp,ra,rc,rs,
                    quality,.5*(sp+phase),.25*(phase+amp+sp+sa)),axis=2)
    require(np.isfinite(result).all(),"Nonfinite fluctuation evidence")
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
