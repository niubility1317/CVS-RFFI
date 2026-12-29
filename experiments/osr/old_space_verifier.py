"""Test whether old identities reside in the discriminating span of the frozen cosine head."""
import numpy as np
from scipy.special import logsumexp
from experiments.pamf_phase2_practical.io import require
from . import initial_head_verifier as old,protected_cohort_verifier as guard
from .association_verifier import combine
from .frozen_registration import RegisteredBank

VERSION="osr-old-head-subspace-f0-c8-v1"
INPUT=(old.INPUT[0]+161,)
WIDTH,AUX=old.WIDTH+160,old.AUX+1
FIELDS=("ratio","span","residual","uncentered","virtual","nearest","nearest_full",
        "coherence","support_ratio","support_residual")
METHODS=("ratio","guarded",*FIELDS[1:],"consensus","hard","residual_hard","virtual_hard","head_hard")
PRIMARY="ratio"


def project(x,head):
    # Six original columns span at most five independent differences.
    W=head-head.mean(1,keepdims=True)
    U,d,_=np.linalg.svd(W,full_matrices=False)
    basis=U[:,d>d[0]*1.e-7]
    return (x@basis)@basis.T


def encode(reader,iq,device,batch):
    import torch
    from experiments.pamf_phase2_practical.fast_transfer import to_numpy
    a=old.encode(reader,iq,device,batch)
    # A cosine classifier on unit basis vectors gives the scaled, normalized original rows.
    with torch.inference_mode():
        W=to_numpy(reader.classify_features(torch.eye(160,device=device)),np.float64)
    require(W.shape==(160,6) and np.isfinite(W).all(),"Invalid original classifier")
    h=project(a[:,:160],W)
    scores=a[:,-48:].reshape(-1,8,6).mean(1)
    delta=scores-a[:,:160]@W
    error=np.max(abs(delta-delta.mean(1,keepdims=True)),axis=1)
    return np.column_stack((a,h,error))


def measure(iq):
    require(iq.ndim==2 and iq.shape[1:]==INPUT and np.isfinite(iq).all(),"Wrong head observations")
    x,e=old.measure(iq[:,:old.INPUT[0]])
    return np.column_stack((x,iq[:,-161:-1])),np.column_stack((e,iq[:,-1]))


def components(x):
    original=x[:,:160]
    span=x[:,-160:]
    z=x[:,old.WIDTH-48:old.WIDTH].reshape(-1,8,6).mean(1)
    energy=logsumexp(z-z.mean(1,keepdims=True),axis=1)-np.log(6.)
    return original,span,original-span,energy


def length(x):
    return np.maximum(np.linalg.norm(x,axis=-1),1.e-10)


def fit(x):
    n,k=x.shape[:2]
    original,span,residual,energy=components(x.reshape(-1,WIDTH))
    centers=original.reshape(n,k,-1).mean(1)
    outside=residual.reshape(n,k,-1).mean(1)
    residual_center=outside.mean(0)
    alpha=energy.mean()/length(residual-residual_center).mean()
    return centers,outside,float(alpha)


def statistics(state,x):
    centers,outside,alpha=state
    original,span,residual,energy=components(x)
    dist=length(residual-outside.mean(0))
    within=length(span)
    # Matched support-only baseline: use the span of the six learned class-center differences.
    centered=original-centers.mean(0)
    projected=project(centered,centers.T)
    off=length(centered-projected)
    return np.column_stack((np.log(within/dist),within,-dist,np.log(within/length(residual)),
              energy-alpha*dist,-length(residual[:,None]-outside).min(1),
              -length(original[:,None]-centers).min(1),length(original),np.log(length(projected)/off),-off))


def calibrate(values,error):
    (states,ref),info=old.calibrate(values[:,:,:old.WIDTH],error[:,:,:old.AUX])
    original=values[:6]
    folds=[]
    for j in range(5):
        fitted=fit(np.delete(original,j,axis=1))
        folds.append((fitted,np.sort(statistics(fitted,original[:,j]),axis=0)))
    t=np.stack([u for _,u in folds])
    info.update(subspace=FIELDS,location=t.mean((0,1)).tolist(),dispersion=t.std((0,1)).tolist(),
                scale=[g[2] for g,_ in folds],reconstruction=float(error[:,:,1].max()))
    return (states,ref,folds),info


def scores(model,x,e):
    states,ref,folds=model
    protected=guard.scores(states,x[:,:old.WIDTH-48],e[:,:1])[:,:,0]
    oldvalue=old.statistics(x[:,old.WIDTH-48:old.WIDTH].reshape(-1,8,6))
    confidence=np.log(old.ranks(ref,oldvalue)[:,:1]/.1)
    count=np.zeros((len(x),len(FIELDS)),dtype=int)
    for state,held in folds:
        t=statistics(state,x)
        for i in range(len(FIELDS)):
            count[:,i]+=np.searchsorted(held[:,i],t[:,i],side="right")
    z=np.log((count+1.)/3.1)
    cols=(z[:,:1],protected,*(a[:,None] for a in z.T[1:]),confidence,
          z[:,:1],z[:,2:3],z[:,4:5],confidence)
    return np.stack(np.broadcast_arrays(*cols),axis=2)


def decision(margin,raw,original):
    q=raw[...,1]
    base=combine(margin,q)
    result=combine(np.asarray(margin)[...,None],q[...,None]+np.minimum(raw,0.))
    result[...,1]=base
    result[...,12:]=np.minimum(base[...,None],raw[...,12:])
    return np.where(np.asarray(original)[...,None],result,base[...,None])


def fuse(control,measurement,keys,bases):
    original=np.arange(control.shape[1])<6
    return np.concatenate((control,measurement,*(decision(control[:,:,keys.index(k)],measurement,original)
                           for k in bases)),axis=2)


class Bank(RegisteredBank):
    version,methods,primary=VERSION,METHODS,PRIMARY
    input_shape,width,aux=INPUT,WIDTH,AUX
    measure=staticmethod(measure)
    calibrate=staticmethod(calibrate)
    scores=staticmethod(scores)

    def verify(self,iq,name,margin,*,space,method=PRIMARY):
        require(space and space==self.space and name in self.names and method in METHODS
                and iq.shape==INPUT and np.isfinite(margin),"Wrong observation, rule or name")
        j=self.names.index(name)
        data=scores(self.model,*measure(iq[None]))[0,j]
        value=float(decision(margin,data,j<6)[METHODS.index(method)])
        return dict(candidate=name,accepted=value>=0,output=name if value>=0 else None,margin=value)
