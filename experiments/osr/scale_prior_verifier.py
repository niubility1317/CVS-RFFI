"""Marginalize packet location and scale with a support-derived Gaussian reference."""
import numpy as np
from scipy.special import logsumexp
from experiments.pamf_phase2_practical.io import require
from . import projected_verifier as radial
from .projected_verifier import prev,base,MODES

SPACE="osr-scale-prior-v1"
KINDS=("conjugate","flat","scale","location","center","absolute","radial","plugin")
AUX=tuple("h_"+k for k in KINDS)
LINKS=("add","difference","common","gate")
POLICIES=("live","floor","review")
RULES=tuple(action+"_"+link+"_"+k for action in POLICIES for link in LINKS for k in KINDS)
ARMS=prev.ARMS+AUX+RULES
PRIMARY="review_add_conjugate"


def integrated(lr,s2,lam,nu,*,fixed=False):
    """Null posterior of precision after eliminating the common packet mean."""
    n=lr.shape[1]
    require(n>1 and lam>=0 and nu>=0 and s2>=0 and np.isfinite(s2)
            and np.isfinite(lr).all(),"Invalid Gaussian reference")
    if s2==0:
        return np.zeros_like(lr)
    r=(lr+.5*s2)/np.sqrt(s2)
    mean=r.mean(1,keepdims=True)
    residual=r-mean
    shifted=residual+mean*(lam/(n+lam))
    q=(residual**2).sum(1,keepdims=True)+mean**2*(n*lam/(n+lam))
    den=np.sqrt(nu+q)
    v=np.divide(shifted,den,out=np.zeros_like(r),where=den>0)
    d=nu+n-int(lam==0)
    if fixed:
        log_mgf=np.sqrt(s2*d)*v
    else:
        radius=.5*(np.sqrt(d)+np.sqrt(s2)+12.)*(radial._NODES+1.)
        logw=np.log(radial._WEIGHTS)+(d-1.)*np.log(radius)-.5*radius**2
        log_mgf=logsumexp(logw+np.sqrt(s2)*v[...,None]*radius,axis=-1)-logsumexp(logw)
    return np.where(den>0,log_mgf-.5*s2*(1.-1./(n+lam)),0.)


def scores(lr,s2):
    n=lr.shape[1]
    center=lr-lr.mean(1,keepdims=True)-.5*s2*(1.-1./n)
    _,v,valid=radial.centered_unit(lr)
    exact=np.where(valid,radial.radial(v,s2),0.)
    return np.stack((integrated(lr,s2,1.,4.),integrated(lr,s2,0.,4.),
                     integrated(lr,s2,1.,0.),lr-(lr.sum(1,keepdims=True)+.5*s2*(n-1))/(n+1.),
                     center,lr,exact,integrated(lr,s2,1.,4.,fixed=True)),axis=-1)


def local(claim,member,lr,s2):
    h=scores(lr,s2)
    c=claim[:,:,None]
    r=np.tanh(.5*member[:,:,None])
    u=.5*(h-np.log(claim.shape[1]))
    original=np.maximum(c,r)
    candidates=np.stack((np.maximum(c+u,r),np.maximum(c+.5*(h-lr[:,:,None]),r),
                         original+u,np.broadcast_to(original,h.shape)),axis=-2)
    reopen=np.minimum(c,np.tanh(u))
    require(np.isfinite(candidates).all() and np.isfinite(reopen).all(),"Bad scale integration")
    return h,candidates,reopen


def revise(mode,last,current,gate):
    if mode=="live":
        return current
    if mode=="floor":
        return np.minimum(last,current)
    require(mode=="review","Invalid history rule")
    return np.minimum(current,np.maximum(last,gate))


def update(history,controls,values,*,modes,cut):
    old=0 if history is None else history.shape[1]
    ref=prev.update(None if not old else history[:,:,:len(prev.ARMS)],controls,values,modes=modes,cut=cut[:9])
    c=controls[:,:,base.REFERENCE.index("tangent_link")]
    r=controls[:,:,base.REFERENCE.index("clipped")]
    h,now,gate=local(c,r,values[:,:,2],cut[9,0])
    out=[ref,h]
    for mode in POLICIES:
        x=now.copy()
        if old:
            cols=[ARMS.index(mode+"_"+link+"_"+key) for link in LINKS for key in KINDS]
            before=history[:,:old,cols].reshape(now[:,:old].shape)
            x[:,:old]=revise(mode,before,now[:,:old],gate[:,:old,None,:])
        out.append(x.reshape(*x.shape[:2],-1))
    return np.concatenate(out,axis=-1)


class Bank(prev.Bank):
    version=SPACE
    shape=(10,3)
    rules=prev.RULES+RULES
    fit=staticmethod(radial.calibrate)
    update_gallery=staticmethod(update)

    def verify(self,name,frames,*,space,arm=PRIMARY):
        if arm in prev.RULES or arm==base.BASELINE:
            return super().verify(name,frames,space=space,arm=arm)
        require(space and space==self.space and name in self.names and arm in RULES,"Wrong space or rule")
        j=self.names.index(name)
        mode,link,key=arm.split("_")
        l,k=LINKS.index(link),KINDS.index(key)
        old=0
        score=None
        for n,cut,frame in zip(self.sizes,self.cuts,frames,strict=True):
            if j<n:
                z,c,r=frame
                require(z.shape==(6,n) and c.shape==r.shape==(n,),"Invalid scale frame")
                lr=self.evidence(z[None],None,old,cut)[:,:,2]
                _,now,gate=local(c[None],r[None],lr,cut[9,0])
                x=now[0,j,l,k]
                score=x if score is None else revise(mode,score,x,gate[0,j,k])
            old=n
        require(score is not None and np.isfinite(score),"Missing scale decision")
        return dict(candidate=name,margin=float(score),accepted=bool(score>=0),output=name if score>=0 else None)
