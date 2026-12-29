"""Classwise projected-normal scores, with separate candidate and member re-entry."""
import numpy as np
from scipy.special import logsumexp,roots_legendre
from experiments.pamf_phase2_practical.io import require
from . import renewal_verifier as prev
from .renewal_verifier import base

SPACE="osr-projected-gallery-v1"
MODES=prev.MODES
TERMS=("radial","centered","fixed_radius","absolute","reverse","plain")
POLICIES=("live","floor","identity","other","either","unpenalized")
RULES=tuple(action+"_"+key for action in POLICIES for key in TERMS)
AUX=("gallery_claim","gallery_new")+tuple("rest_"+k for k in TERMS[:-1])
ARMS=prev.ARMS+AUX+RULES
PRIMARY="either_radial"
_NODES,_WEIGHTS=roots_legendre(48)


def calibrate(K,old):
    state,info=prev.calibrate(K,old)
    s2=info["separation"]
    require(s2>=0 and np.isfinite(s2),"Invalid separation")
    return np.vstack((state,[s2,1.,0.])),info


def centered_unit(x):
    x=x-x[...,:1]
    y=x-x.mean(-1,keepdims=True)
    size=np.linalg.norm(y,axis=-1,keepdims=True)
    valid=size>0.
    return y,np.divide(y,size,out=np.zeros_like(y),where=valid),valid


def radial(v,s2):
    """Known directional shift vs spherical null in the (m-1)-dimensional contrast plane."""
    m=v.shape[-1]
    d=m-1
    radius=.5*(np.sqrt(d)+np.sqrt(s2)+12.)*(_NODES+1.)
    mass=np.log(_WEIGHTS)+(d-1.)*np.log(radius)-.5*radius**2
    # Normalizing the quadrature by the same null integral cancels constants.
    return (logsumexp(mass+np.sqrt(s2)*v[...,None]*radius,axis=-1)
            -logsumexp(mass)-.5*s2*(1.-1./m))


def features(lr,old,s2):
    n=lr.shape[1]
    _,unit,valid=centered_unit(lr)
    own=np.where(valid,radial(unit,s2),0.)
    idx=np.broadcast_to(np.arange(n),(n,n))[~np.eye(n,dtype=bool)].reshape(n,n-1)
    others=lr[:,idx]
    m=n-1
    y,v,ok=centered_unit(others)
    angular=np.where(ok,radial(v,s2),0.)
    cost=.5*s2*(1.-1./m)
    def mix(x):
        return logsumexp(x,axis=-1)-np.log(m)
    rev=np.where(ok,radial(-v,s2),0.)
    fixed=np.where(ok,np.sqrt(s2*(m-1))*v-cost,0.)
    # For an old nominee all the last n-old columns in the reduced gallery are new.
    fresh=np.zeros_like(own)
    if old:
        fresh[:,:old]=angular[:,:old,old-1:].max(-1)-np.log(m)
    return np.stack((own,fresh,mix(angular),mix(y-cost),mix(fixed),
                     mix(others),mix(rev)),axis=-1)


def descriptors(lr,old,s2):
    require(lr.ndim==2 and 0<=old<lr.shape[1] and lr.shape[1]>=4 and
            np.isfinite(lr).all() and np.isfinite(s2) and s2>=0.,"Invalid projected gallery")
    return np.concatenate([features(lr[i:i+48],old,s2) for i in range(0,len(lr),48)])


def local(claim,rescue,features):
    n=claim.shape[1]
    extra=np.concatenate((features[:,:,2:],np.zeros((*claim.shape,1))),axis=-1)
    now=np.maximum(claim[:,:,None],np.tanh(.5*(rescue[:,:,None]+extra)))
    identity=np.minimum(claim,np.tanh(.5*(features[:,:,0]-np.log(n))))
    without_penalty=np.minimum(claim,np.tanh(.5*features[:,:,0]))
    member=np.tanh(.5*np.minimum(rescue,features[:,:,1]))
    both=np.maximum(identity,member)
    return now,dict(identity=identity,other=member,either=both,unpenalized=without_penalty)


def revise(mode,last,now,gate):
    if mode=="live":
        return now
    if mode=="floor":
        return np.minimum(last,now)
    return np.minimum(now,np.maximum(last,gate))


def update(history,controls,values,*,modes,cut):
    old=0 if history is None else history.shape[1]
    ref=prev.update(None if not old else history[:,:,:len(prev.ARMS)],controls,values,modes=modes,cut=cut[:9])
    claim=controls[:,:,base.REFERENCE.index("tangent_link")]
    rescue=controls[:,:,base.REFERENCE.index("clipped")]
    aux=descriptors(values[:,:,2],old,cut[9,0])
    now,gates=local(claim,rescue,aux)
    result=[ref,aux]
    for mode in POLICIES:
        x=now.copy()
        if old:
            cols=[ARMS.index(mode+"_"+key) for key in TERMS]
            gate=gates[mode][:,:old,None] if mode in gates else None
            x[:,:old]=revise(mode,history[:,:old,cols],now[:,:old],gate)
        result.append(x)
    return np.concatenate(result,axis=-1)


class Bank(prev.Bank):
    version=SPACE
    shape=(10,3)
    rules=prev.RULES+RULES
    fit=staticmethod(calibrate)
    update_gallery=staticmethod(update)

    def verify(self,name,frames,*,space,arm=PRIMARY):
        if arm in prev.RULES or arm==base.BASELINE:
            return super().verify(name,frames,space=space,arm=arm)
        require(space and space==self.space and name in self.names and arm in RULES,"Wrong space or claim")
        j=self.names.index(name)
        mode,key=arm.split("_",1)
        old=0
        score=None
        for n,cut,frame in zip(self.sizes,self.cuts,frames,strict=True):
            if j<n:
                z,c,r=frame
                require(z.shape==(6,n) and c.shape==r.shape==(n,),"Bad gallery frame")
                lr=self.evidence(z[None],None,old,cut)[:,:,2]
                desc=descriptors(lr,old,cut[9,0])
                now,gates=local(c[None],r[None],desc)
                gate=gates[mode][0,j] if mode in gates else None
                current=now[0,j,TERMS.index(key)]
                score=current if score is None else revise(mode,score,current,gate)
            old=n
        require(score is not None and np.isfinite(score),"Missing gallery score")
        return dict(candidate=name,margin=float(score),accepted=bool(score>=0),output=name if score>=0 else None)
