"""Recover phase-dependent feature magnitude information before per-view normalization."""
import numpy as np
from scipy.special import logsumexp
from experiments.pamf_phase2_practical.io import require
from . import association_verifier as observed, joint_history_verifier as history
from .association_verifier import combine
from .frozen_registration import RegisteredBank,STAGES

VERSION="osr-orbit-radius-c8-v1"
SIZE=35
WIDTH,AUX=observed.WIDTH+SIZE,observed.AUX
INPUT=(observed.INPUT[0]+SIZE,)
CHANNELS=("identity","time","frequency","pa","sig0","sig1","sig2")
METHODS=("initial","paired","guarded","mean","ripple","joint","named","peak","veto","admit",
         "now","first_stage","raw","raw_mean","raw_ripple","raw_named")
PRIMARY="initial"


def amplitudes(phases):
    def magnitude(f):
        v=[f[k] for k in ("z_id","t_emb","f_emb","pa_local")]+list(np.split(f["sig_views"],3,axis=1))
        return np.column_stack([np.linalg.norm(np.asarray(a,dtype=float),axis=1) for a in v])
    radii=np.stack([magnitude(f) for f in phases],axis=1)
    require(radii.shape[1:]==(8,7) and np.isfinite(radii).all() and (radii>0).all(),"Missing PAMF response")
    harmonic=np.fft.rfft(np.log(radii),axis=1,norm="forward")
    return np.column_stack((harmonic[:,0].real,abs(harmonic[:,1:]).reshape(len(radii),-1)))


def encode(reader,iq,device,batch):
    from experiments.pamf_phase2_practical import phase_orbit as orbit
    from .gallery import views
    def capture(phases):
        return dict(orbit.ensemble_moments(phases),radius=amplitudes(phases))
    f,_=orbit.extract(reader,iq,device,batch=batch,aggregate=capture,phase_eighths=True,fast_transfer=True)
    a=f.pop("radius")
    return np.column_stack((views(f,f)[:,:8].reshape(len(iq),-1),iq.reshape(len(iq),-1),a))


def measure(iq):
    require(iq.ndim==2 and iq.shape[1:]==INPUT and np.isfinite(iq).all(),"Invalid phase orbit")
    x,e=observed.measure(iq[:,:-SIZE])
    return np.column_stack((x,iq[:,-SIZE:])),e


def fit(v):
    k=v.shape[1]
    centers=v.mean(1)
    m=centers.mean(0)
    w=v.var(1,ddof=1).mean(0).clip(1.e-10)
    between=(centers.var(0,ddof=1)-w/k).clip(0.)
    eta=k*between/(w+k*between)
    return m,m+eta*(centers-m),w+between,w+(1.-eta)*between,eta


def likelihood(model,x):
    m,a,V,P,_=model
    z=.5*(np.log(V/P)+(x[:,None]-m)**2/V-(x[:,None]-a)**2/P)
    # Pool each set of dependent phase magnitudes before mixing the candidate names.
    level=z[:,:,:7].mean(2)
    ripple=z[:,:,7:].mean(2)
    all_names=.5*(level+ripple)
    def mix(t):
        return logsumexp(t,axis=1)-np.log(t.shape[1])
    return np.column_stack((mix(all_names),mix(level),mix(ripple),all_names.max(1))),all_names


def trials(v):
    n=len(v)
    present,absent=[],[]
    for slot in range(5):
        a=np.delete(v,slot,axis=1)
        for missing in range(n):
            keep=np.arange(n)!=missing
            q,_=likelihood(fit(a[keep]),v[:,slot])
            present.append(q[keep])
            absent.append(q[missing])
    return np.concatenate(present),np.stack(absent)


def calibrate(values,error):
    base,info=history.calibrate(values[:,:,:-SIZE],error)
    models,logs=[],[]
    for n in STAGES:
        if n>len(values):
            break
        v=values[:n,:,-SIZE:]
        p,q=trials(v)
        a,b=p.mean(0),q.mean(0)
        var=.5*(p.var(0)+q.var(0))
        w=(a-b)/var.clip(1.e-10)
        state=fit(v)
        require(np.isfinite(w).all(),"Invalid radial calibration")
        models.append((n,state,.5*(a+b),w))
        logs.append(dict(n=n,positive=a.tolist(),negative=b.tolist(),variance=var.tolist(),
                         sd=v.reshape(-1,SIZE).std(0).tolist(),shrinkage=state[-1].tolist()))
    return (base,models),dict(radius=logs,**info)


def scores(model,x,e):
    base,models=model
    prior=history.scores(base,x[:,:-SIZE],e)
    paired=prior[:,:,history.METHODS.index("paired")]
    guarded=prior[:,:,history.METHODS.index("guarded")]
    u=np.empty((*paired.shape,5))
    old=0
    for n,state,m,w in models:
        raw,names=likelihood(state,x[:,-SIZE:])
        z=(raw-m)*w
        u[:,old:n,:4]=z[:,None]
        u[:,old:n,4]=names[:,old:n]
        old=n
    both,level,ripple,peak,member=np.moveaxis(u,2,0)
    original=np.arange(n)<6
    return np.stack((paired+both*original,paired,guarded,paired+level*original,paired+ripple*original,
           paired+both,paired+member*original,paired+peak*original,paired+np.minimum(both,0.)*original,
           paired+np.maximum(both,0.)*original,paired+z[:,:1],paired+(n==6)*both,
           both,level,ripple,member),axis=2)


class Bank(RegisteredBank):
    version,methods,primary=VERSION,METHODS,PRIMARY
    input_shape,width,aux=INPUT,WIDTH,AUX
    measure=staticmethod(measure)
    calibrate=staticmethod(calibrate)
    scores=staticmethod(scores)
    combine=staticmethod(combine)
