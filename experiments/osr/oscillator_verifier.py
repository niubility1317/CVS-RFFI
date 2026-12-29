"""Measurement-aware clock evidence from a single received WiSig short training field."""
import numpy as np
from experiments.pamf_phase2_practical.io import require
from .preamble import align

VERSION="osr-clock-posterior-v1"
TONES=np.r_[-6:0,1:7]
RAD_TO_PPM=np.array([25.e6/(20*2450.),1.e6])/(2.*np.pi)
METHODS=("carrier","sample","joint","extra","pooled_carrier","pooled_sample",
         "pooled_joint","pooled_extra","gaussian_extra","pooled_gaussian_extra")
PRIMARY="extra"


def estimate(y,t):
    """Weighted small-rotation fit after common carrier derotation."""
    h=y.mean(1)
    dt=t-t.mean()
    h2=abs(h)**2
    k=TONES
    energy=h2.sum(1)
    require((energy>1.e-14).all(),"Unobservable STF tones")
    center=(h2*k).sum(1)/energy
    f=k-center[:,None]
    moment=(h2*f**2).sum(1)
    require((moment>1.e-12*energy).all(),"Unobservable sampling clock")
    # Profiling one constant complex amplitude per tone removes delay and gain.
    v=np.imag((y*dt[None,:,None]).sum(1)*h.conj())/(dt@dt)
    b=(v*f).sum(1)/moment
    a=v.sum(1)/energy-center*b
    return np.column_stack((a,b))


def measure(iq):
    require(iq.ndim==3 and iq.shape[1:]==(2,256) and np.isfinite(iq).all(),
            "Expected aligned 25 MHz received IQ")
    wave,omega=align(iq)
    y=np.fft.fft(wave[:,20:180].reshape(-1,8,20),axis=2,norm="ortho")[:,:,TONES]
    t=np.arange(8,dtype=float)
    x=estimate(y,t)
    x[:,0]+=omega
    x*=RAD_TO_PPM
    # All deletions retain the coarse rotation of this same packet.
    omit=np.stack([estimate(np.delete(y,i,axis=1),np.delete(t,i))*RAD_TO_PPM for i in range(8)],axis=1)
    d=omit-omit.mean(1,keepdims=True)
    error=(7./8.)*(d.swapaxes(1,2)@d)
    require(np.isfinite(x).all() and np.isfinite(error).all(),"Nonfinite clock estimates")
    return x,error


def nonnegative(matrix,unit):
    """Project onto the PSD cone in marginal within-device standard deviation units."""
    u=np.sqrt(np.maximum(np.diag(unit),1.e-10))
    scale=np.outer(u,u)
    eig,V=np.linalg.eigh(.5*(matrix+matrix.T)/scale)
    return ((V*np.maximum(eig,0.))@V.T)*scale


def calibrate(values,error):
    n=len(values)
    centers=values.mean(1)
    mean=centers.mean(0)
    dx=values-centers[:,None]
    within=np.einsum("nki,nkj->ij",dx,dx)/(n*4.)
    ridge=np.diag(1.e-6*np.maximum(np.diag(within),1.e-4))
    latent=nonnegative(np.cov(centers.T)-within/5.,within)
    latent=(n*latent+2.*np.diag(np.diag(latent)))/(n+2.)
    irreducible=nonnegative(within-error.mean((0,1)),within)+ridge
    pooled=within+ridge
    def posterior(V):
        # Conditional mean and covariance given the observed five-shot center.
        gain=np.linalg.solve(latent+V,latent.T).swapaxes(-1,-2)
        pred=mean+(gain@(centers-mean)[...,None])[...,0]
        cov=latent-gain@latent
        return pred,.5*(cov+cov.swapaxes(-1,-2))
    variable=posterior((irreducible+error.mean(1))/5.)
    shared=posterior(np.broadcast_to(pooled/5.,(n,2,2)))
    return (mean,latent,irreducible,pooled,variable,shared),dict(
            within=within.tolist(),between=latent.tolist(),jackknife=error.mean((0,1)).tolist(),
            residual=irreducible.tolist(),mean=mean.tolist())


def log_density(x,cov):
    # Up to constants independent of the tested hypothesis, return both marginals and the joint.
    var=np.diagonal(cov,axis1=-2,axis2=-1)
    a,b=var[...,0],var[...,1]
    c=cov[...,0,1]
    det=a*b-c*c
    require((var>0).all() and (det>0).all(),"Nonpositive predictive covariance")
    p,q=x[...,0],x[...,1]
    mahal=(p*p*b+q*q*a-2.*p*q*c)/det
    r=np.stack((p*p/a,q*q/b,np.maximum(mahal,0.)),axis=-1)
    logvol=np.log(np.stack((a,b,det),axis=-1))
    # Student t4 with covariance cov has scale matrix cov/2.
    t=-.5*(logvol+np.array([5.,5.,6.])*np.log1p(r/2.))
    g=-.5*(logvol+r)
    return t,g


def scores(model,x,error):
    mean,latent,residual,pooled,var,fixed=model
    parts,extra=[],[]
    for (pred,cov),noise in ((var,residual+error),(fixed,pooled+np.zeros_like(error))):
        signal,normal=log_density(x[:,None]-pred[None],noise[:,None]+cov[None])
        target,null=log_density(x-mean,latent+noise)
        t=signal-target[:,None]
        g=normal-null[:,None]
        parts.extend([t,(t[:,:,2]-t[:,:,0])[:,:,None]])
        extra.append((g[:,:,2]-g[:,:,0])[:,:,None])
    result=np.concatenate(parts+extra,axis=2)
    require(np.isfinite(result).all(),"Nonfinite evidence")
    return result


def combine(margin,evidence):
    return margin+np.tanh(.5*evidence)


class Bank:
    """Physical clock branch. Stores estimates from registered supports, never from queries."""
    version=VERSION
    methods=METHODS
    fit=staticmethod(calibrate)
    predictions=staticmethod(scores)

    def __init__(self):
        self.names=self.ids=()
        self.values=np.empty((0,5,2))
        self.errors=np.empty((0,5,2,2))
        self.space=None

    def register(self,iq,names,ids,*,space):
        names,ids=tuple(names),tuple(ids)
        n=len(self.names)+len(names)
        require(space and self.space in (None,space) and n>=3 and names
                and len(set(self.names+names))==n and len(ids)==len(iq)==5*len(names)
                and len(set(self.ids+ids))==5*n,"Wrong enrollment or stale observations")
        x,v=measure(iq)
        values=np.concatenate((self.values,x.reshape(-1,5,2)))
        errors=np.concatenate((self.errors,v.reshape(-1,5,2,2)))
        model,stats=self.fit(values,errors)
        self.values,self.errors,self.space=values,errors,space
        self.model=model
        self.ids+=ids
        self.names+=names
        return stats

    def save(self,file):
        with file.open("xb") as stream:
            np.savez(stream,version=self.version,space=self.space,names=self.names,ids=self.ids,
                     values=self.values,errors=self.errors)

    @classmethod
    def load(cls,file,names,ids,*,space):
        out=cls()
        n=len(names)
        with np.load(file,allow_pickle=False) as a:
            x,v=a["values"],a["errors"]
            require(str(a["version"])==cls.version and str(a["space"])==space and space and n>=3
                    and tuple(a["names"])==tuple(names) and tuple(a["ids"])==tuple(ids)
                    and len(set(names))==n and len(set(ids))==len(ids)==5*n
                    and x.shape==(n,5,2) and v.shape==(n,5,2,2)
                    and np.isfinite(x).all() and np.isfinite(v).all(),"Stale clock model")
        out.names,out.ids,out.space=tuple(names),tuple(ids),space
        out.values,out.errors=x,v
        out.model=cls.fit(x,v)[0]
        return out

    def verify(self,iq,name,margin,*,space,method=PRIMARY):
        require(self.space==space and space and name in self.names and np.isfinite(margin)
                and method in self.methods and iq.shape==(2,256),"Wrong clock input or rule")
        evidence=self.predictions(self.model,*measure(iq[None]))[0,self.names.index(name),self.methods.index(method)]
        result=float(combine(margin,evidence))
        return dict(candidate=name,accepted=result>=0,output=name if result>=0 else None,margin=result)
