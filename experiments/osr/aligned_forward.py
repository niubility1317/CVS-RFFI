"""Integrate a shared complex preamble perturbation through each packet's response."""
import sys
import numpy as np
from experiments.pamf_phase2_practical.io import require
from . import aligned_ramp as ramp
from .aligned_ramp import base,parent,prev,SHAPE,CONTROLS

SPACE=ramp.SPACE+"-forward-v1"
OBS=(2,6,20)
WIDTH=156+120
REFERENCE=("ramp","raw_ramp","restored_ramp","matched","steady","filter")
EXTRA=("joint","raw_joint","restored_joint","relative","point","volume","diagonal",
       "leading","trailing","stable_joint","fixed_prior","sham","joint_center")
MODES=REFERENCE+EXTRA
ARMS=CONTROLS+MODES+tuple(k+"_link" for k in MODES)+tuple("locked_"+k for k in MODES)
PRIMARY="locked_joint"


def paired(raw,restored):
    core=base.paired(raw,restored).reshape(len(raw),2,156)
    obs=np.stack([ramp.observe(x,sufficient=True) for x in (raw,restored)],axis=1)
    return np.concatenate((core,obs.reshape(len(raw),2,-1)),axis=2)


def split(data):
    require(data.shape[1:]==(2,WIDTH) and np.isfinite(data).all(),"Wrong forward descriptor")
    return data[:,:,:156].reshape(len(data),*SHAPE),data[:,:,156:].reshape(len(data),*OBS)


def inner(x,y):
    return np.sum(x.conj()*y,axis=-1).real


def solve(C,v):
    return np.linalg.solve(C,v[...,None])[...,0]


def sufficient(x):
    """Recover A*e from the stored ridge coordinate; common channel phase cancels in A*A."""
    x=x.astype(np.complex128)
    design=np.einsum("...l,tlk->...tk",x[...,4,:11],ramp.BASIS,optimize=True)
    gram=design.conj().swapaxes(-2,-1)@design
    noise=x[...,5,0].real
    lam=noise+.05*gram.trace(axis1=-2,axis2=-1).real/20.+1.e-8
    G=gram/lam[...,None,None]
    rhs=(G+np.eye(20))@x[...,:2,:].swapaxes(-2,-1)
    return G,rhs,x[...,5,1:3].real/lam[...,None],noise/lam


def center_stats(data,k,*,field=0,part=slice(None),sham=False):
    G,z,c,floor=data
    p=G.shape[-1]
    z=z[...,field]
    mean=solve(G.sum(0)+np.eye(p),z.sum(0))
    d=z-(G@mean[...,None])[...,0]
    power=c[...,field]-inner(mean,z+d)
    # Estimate the common envelope variance from distinct shots of the same device.
    B=G[...,part,part]
    t=d[...,part]
    n=len(t)//k
    a=t.reshape(n,k,*t.shape[1:])
    H=B.reshape(n,k,*B.shape[1:])
    if sham:
        i,j=np.arange(n)[:,None],np.arange(k)
        a,H=a[(i+j)%n,j],H[(i+j)%n,j]
    cross=inner(a.sum(1),a.sum(1)).sum(0)-inner(t,t).sum(0)
    den=(abs(H.sum(1))**2).sum((0,2,3))-(abs(B)**2).sum((0,2,3))
    rho=np.maximum(0.,cross/np.maximum(den,1.e-12))
    trace=B.trace(axis1=-2,axis2=-1).real
    residual=(power-rho*trace).mean(0)/45.
    eta=np.maximum(residual,floor.mean(0)+1.e-6)
    return mean,rho,eta


def normal(data,model,*,field=0,part=slice(None)):
    G,z,_,_=data
    mu,rho,eta=model
    d=z[...,field]-(G@mu[...,None])[...,0]
    return (G[...,part,part]*(rho/eta)[...,None,None],
            d[...,part]*(np.sqrt(rho)/eta)[...,None])


def log_integral(G,z):
    C=G+np.eye(G.shape[-1])
    val=inner(z,solve(C,z))
    sign,logdet=np.linalg.slogdet(C)
    require((sign.real>0).all() and np.isfinite(logdet).all(),"Invalid posterior precision")
    return val,logdet


def predict(support,q,k,*,diagonal=False):
    g,v=support
    n=len(g)//k
    g=g.reshape(n,k,*g.shape[1:]).sum(1)
    v=v.reshape(n,k,*v.shape[1:]).sum(1)
    h,w=q
    if diagonal:
        eye=np.eye(g.shape[-1])
        g,h=g*eye,h*eye
    a,b=log_integral(g,v)
    c,d=log_integral(h,w)
    m,l=log_integral(g[None]+h[:,None],v[None]+w[:,None])
    volume=b[None]+d[:,None]-l
    bf=m-a[None]-c[:,None]+volume
    u=solve(g+np.eye(g.shape[-1]),v)
    point=2.*inner(w[:,None],u[None])-inner(u[None],(h[:,None]@u[None,...,None])[...,0])
    return bf,point-c[:,None]+d[:,None],volume,u


def distances(support,q):
    n,k=support.shape[:2]
    x=support.reshape(n*k,*OBS)
    legacy=ramp.distances(support[:,:,:,:5,:],q[:,:,:5,:])
    controls=legacy[:,:,[ramp.MODES.index(key) for key in REFERENCE]]
    bank,probe=sufficient(x),sufficient(q)
    def run(model,*,field=0,part=slice(None),diagonal=False):
        return predict(normal(bank,model,field=field,part=part),
                       normal(probe,model,field=field,part=part),k,diagonal=diagonal)
    model=center_stats(bank,k)
    bf,point,volume,u=run(model)
    joint=bf.mean(2)
    relative=joint-(joint.sum(1,keepdims=True)-joint)/(n-1)
    diag=run(model,diagonal=True)[0].mean(2)
    first=slice(0,4)
    later=slice(4,20)
    leading=run(center_stats(bank,k,part=first),part=first)[0].mean(2)
    trailing=run(center_stats(bank,k,part=later),part=later)[0].mean(2)
    stable=run(center_stats(bank,k,field=1),field=1)[0].mean(2)
    fixed=run((np.zeros_like(model[0]),np.ones(2),np.ones(2)))[0].mean(2)
    sham=run(center_stats(bank,k,sham=True))[0].mean(2)
    center=model[0]+np.sqrt(model[1])[:,None]*u
    dist=(abs(q[:,None,:,0]-center)**2).mean((2,3))
    ratio=np.log(np.maximum((dist.sum(1,keepdims=True)-dist)/(n-1),0.)+1.e-8)-np.log(dist+1.e-8)
    extra=np.stack((joint,bf[:,:,0],bf[:,:,1],relative,point.mean(2),volume.mean(2),diag,
                    leading,trailing,stable,fixed,sham,ratio),axis=2)
    return np.concatenate((controls,extra),axis=2)


def calibration(x):
    cut,stats=ramp.calibrate(x,score=distances)
    n,k=x.shape[:2]
    obs=sufficient(x.reshape(n*k,*OBS))
    for name,kwargs in (("onset",{}),("steady",dict(field=1)),("sham",dict(sham=True))):
        _,rho,eta=center_stats(obs,k,**kwargs)
        stats[name+"_variance"]=rho.tolist()
        stats[name+"_noise"]=eta.tolist()
    return cut,stats


def combine(history,controls,extra):
    return ramp.combine(history,controls,extra,modes=MODES,arms=ARMS)


class Bank(ramp.Bank):
    verifier="aligned_forward"
    space=SPACE
    arms=ARMS
    modes=MODES
    primary=PRIMARY
    obs=OBS
    unpack=staticmethod(split)
    score=staticmethod(distances)
    calibration=staticmethod(calibration)
    combine=staticmethod(combine)


def run_frozen(*args):
    return ramp.run_frozen(*args,bank_type=Bank)


if __name__=="__main__":
    base.run(*sys.argv[1:],bank_type=Bank,frozen=run_frozen,descriptor=paired)
