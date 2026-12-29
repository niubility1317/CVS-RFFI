"""Selection-aware wrong-name calibration, using only labeled enrollment folds."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import softmax
from experiments.pamf_phase2_practical.io import require
from . import repeatability_verifier as prior
from .repeatability_verifier import previous,shot,prev,base,MODES,LINKS,POLICIES,nominate

SPACE="osr-error-selection-v1"
KINDS=("selected","natural","forced_temp","forced","hard","weighted","separate","arrival","both",
       "within_only","between_only","location_only","member","out","none")
RULES=tuple(a+"_"+b+"_"+k for a in POLICIES for b in LINKS for k in KINDS)
FIELDS=("peer_between","peer_within","peer_ratio","gallery_ratio","proxy_level")
AUX=("h_conjugate",)+tuple("shot_"+k for k in KINDS[:-1])+FIELDS
ARMS=prev.ARMS+AUX+RULES
PRIMARY="review_direct_selected"


def folds(raw):
    n=len(raw)
    x=shot.packed(raw.reshape(-1,16,320))
    gram=x@x.swapaxes(1,2)
    blocks=np.arange(5*n).reshape(n,5)
    pos,neg=[],[]
    for f in range(5):
        test=blocks[:,f]
        train=np.delete(blocks,f,axis=1)
        for hidden in range(n):
            keep=np.arange(n)!=hidden
            ix=train[keep].ravel()
            t=prior.measurements(gram[:,test][:,:,ix],gram[:,ix][:,:,ix],4)
            pos.append(t[keep])
            neg.append(t[hidden])
    a,b=np.concatenate(pos),np.stack(neg)
    return a,b,np.tile(np.arange(n-1),5*n)


def temperature(z,y,n):
    # Inverse temperature, regularized about the original unit scale.
    true=z[np.arange(len(z)),y]
    def grad(beta):
        return beta-1.+n*((softmax(beta*z,axis=1)*z).sum(1)-true).mean()
    if grad(0.)>=0:
        return 0.
    return float(brentq(grad,0.,2.+n*float(np.ptp(z,axis=1).max())))


def choices(z,y,beta,forced):
    allowed=np.arange(z.shape[1])!=y[:,None]
    if forced:
        w=softmax(np.where(allowed,beta*z,-np.inf),axis=1)
    else:
        w=softmax(beta*z,axis=1)*allowed
    return w


def winners(z):
    a=z==z.max(1,keepdims=True)
    return a/a.sum(1,keepdims=True)


def model(a,b,u,v):
    def estimate(x,p):
        w=p.ravel()/p.sum()
        z=x.reshape(-1,7)
        mu=w@z
        return mu,((z-mu).T*w)@(z-mu)
    x,S=estimate(a,u)
    y,T=estimate(b,v)
    cov=.5*(S+T)
    diff=x-y
    center=.5*(x+y)
    coeff=np.zeros((5,8))
    for i,j in enumerate((2,1,0,4)):
        if cov[j,j]>1.e-12:
            coeff[i,j]=diff[j]/cov[j,j]
    # Two-coordinate contrast retains level information lost in B-W.
    matrix=cov[:2,:2]
    if np.trace(matrix)>1.e-12:
        coeff[4,:2]=np.linalg.pinv(matrix,hermitian=True)@diff[:2]
    coeff[:,-1]=-coeff[:,:7]@center
    return coeff,dict(gap=diff.tolist(),slope=float(coeff[0,2]),center=float(center[2]),
                      coefficient=coeff[4].tolist())


def calibrate(raw):
    n=len(raw)
    a,b,y=folds(raw)
    z=a[:,:,4]
    q=b[:,:,4]
    beta=temperature(z,y,n)
    info=dict(beta=beta,known=len(a),foreign=len(b))
    rows=[]
    for key,temp,force in (("natural",beta,False),("forced_temp",beta,True),("forced",1.,True),
                           ("weighted",1.,False),("hard",None,False)):
        if temp is None:
            u=winners(z)*(np.arange(n-1)!=y[:,None])
            v=winners(q)
        else:
            u=choices(z,y,temp,force)
            v=softmax(temp*q,axis=1)
        mass=u.sum(1)
        if not mass.sum():
            # A perfect top-one proxy yields no error distribution to estimate.
            require(key=="hard","Missing soft error mass")
            info[key]=dict(available=False,mass=0.)
            rows.append(np.zeros(8))
            continue
        coef,stats=model(a,b,u,v)
        info[key]=dict(**stats,available=True,mass=float(mass.mean()),
                       effective_rows=float(mass.sum()**2/(mass@mass)))
        if key=="natural":
            extra=coef[1:].copy()
        rows.append(coef[0])
    return np.vstack((rows,extra)).reshape(24,3),info


def contrasts(x,q,z,cut):
    n=len(x)
    old=int(cut[41,2])
    original,_=previous.contrasts(x,q,z,cut[:42])
    out=original[:,:,previous.KINDS.index("out")]
    s=shot.packed(x.reshape(-1,16,320))
    t=prior.measurements(shot.packed(q)@s.swapaxes(1,2),s@s.swapaxes(1,2),5)
    forms=cut[42:].reshape(9,8)
    e=t@forms[:,:7].T+forms[:,7]
    natural,forced_temp,forced,weighted,hard,within,between,location,both=np.moveaxis(e,-1,0)
    arriving=(old>0)&(np.arange(n)>=old)
    parts=(out+natural,natural,forced_temp,forced,hard,weighted,out+both,
           out+natural*arriving,both,within,between,location,out+forced,out,np.zeros_like(out))
    return np.stack(parts,axis=2),t[:,:,:5]


class Bank(previous.Bank):
    version=SPACE
    shape=(66,3)
    rules=prev.RULES+RULES
    arms=ARMS
    kinds=KINDS
    scores=staticmethod(contrasts)

    def fit(self,K,old):
        cut,info=super().fit(K,old)
        extra,stats=calibrate(self.raw[K.shape[1]//5])
        state=np.vstack((cut,extra))
        require(state.shape==Bank.shape and np.isfinite(state).all(),"Invalid selection calibration")
        return state,dict(**info,error_selection=stats)

    def verify(self,name,frames,*,space,arm=PRIMARY,probe=None):
        return super().verify(name,frames,space=space,arm=arm,probe=probe)
