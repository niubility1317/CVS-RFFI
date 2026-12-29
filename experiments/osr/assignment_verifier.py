"""Separate a candidate's direct match from alignment of the incumbent identities."""
import numpy as np

from experiments.pamf_phase2_practical.io import require
from . import anchor_verifier as base

SPACE="osr-assignment-v1"
RAW=("d0","d1","d2","d3","d4","d5","incumbent","dot","exchangeable",
     "excess","paired_z","cyclic","independent")
MODES=("incumbent","direct","dot","exchangeable","excess","paired_z","cyclic","independent",
       "conditional","cos_cond","null_cond","cycle_cond","scalar_cond","six_lr","joint_lr")
RULES=tuple(action+"_"+key for action in base.POLICIES for key in MODES)
ARMS=base.REFERENCE+MODES+RULES
PRIMARY="birth_conditional"


def moments(a):
    """Exact first and second moments of the sum over a uniform column permutation."""
    m=a.shape[-1]
    require(a.shape[-2]==m and m>=2,"Need at least two other devices")
    centered=a-a.mean(-1,keepdims=True)
    centered-=centered.mean(-2,keepdims=True)
    mu=a.sum((-1,-2))/m
    var=(centered**2).sum((-1,-2))/(m-1)
    return mu,var


def standardized(x,var):
    return np.divide(x,np.sqrt(var),out=np.zeros_like(x),where=var>1.e-20)


def assignments(u,p,j,cols):
    """A[q,v,h,k] assigns rival k's response to reference h. Same k across all views."""
    target=p[:,j,cols]
    w=target-target.mean(-1,keepdims=True)
    w=w/np.maximum(np.linalg.norm(w,axis=-1,keepdims=True),1.e-12)
    effect=u[:,:,j,None,None]*target[None,:,:,None]
    v=u[:,:,None,cols]+effect
    raw=v/np.sqrt(v**2+(1.+u[:,:,j,None,None]**2)*(1.-target[None,:,:,None]**2))
    return w[None,:,:,None]*raw/np.sqrt(len(cols))


def statistics(response,pi,old):
    n=response.shape[-1]
    require(response.shape[1:]==(6,n) and (abs(response)<1.).all() and pi.shape==(6,n,n),
            "Bad paired partials")
    u=response/np.sqrt(1.-response**2)
    mask=base.indices(n,old)
    p=-pi
    incumbent=base.angles(base.deleted(response,pi),p,mask).mean(1)
    other=[]
    for j in range(n):
        cols=np.flatnonzero(mask[j])
        a=assignments(u,p,j,cols)
        pooled=a.mean(1)
        actual=pooled.trace(axis1=-2,axis2=-1)
        mu,var=moments(pooled)
        # Independent permutations remove cross-view covariance, strictly a diagnostic.
        independent=moments(a)[1].sum(1)/36.
        shifted=np.roll(pooled,1,axis=-1).trace(axis1=-2,axis2=-1)
        residue=actual-mu
        other.append(np.stack((actual,mu,residue,standardized(residue,var),
                               standardized(shifted-mu,var),standardized(residue,independent)),axis=1))
    result=np.concatenate((response.transpose(0,2,1),incumbent[...,None],np.stack(other,axis=1)),axis=2)
    require(result.shape==(len(response),n,len(RAW)) and np.isfinite(result).all(),"Bad assignment features")
    return result


def linear_rules(a,b):
    """Within-hypothesis covariance. Equal weight per hypothesis, regardless of episode count."""
    def covariance(x):
        d=x-x.mean(0)
        return d.T@d/len(d)
    cov=.5*(covariance(a)+covariance(b))
    mid=.5*(a.mean(0)+b.mean(0))
    diff=a.mean(0)-b.mean(0)
    eye=np.eye(len(RAW))
    axis=lambda key:eye[RAW.index(key)]
    direct=eye[:6].mean(0)
    columns=[axis(k) if k!="direct" else direct for k in MODES[:8]]
    scale=[np.sqrt(w@cov@w+1.e-10) for w in columns]
    d=eye[:6].T
    def project(X):
        return X@np.linalg.pinv(X.T@cov@X,hermitian=True,rcond=1.e-10)@X.T
    left=project(d)
    def residual(w,inverse):
        r=w-inverse@cov@w
        return r*((r@diff)/max(r@cov@r,1.e-10))
    innovation=residual(axis("paired_z"),left)
    six=left@diff
    columns.extend([innovation,residual(axis("incumbent"),left),residual(axis("exchangeable"),left),
                    residual(axis("cyclic"),left),residual(axis("paired_z"),project(direct[:,None])),
                    six,six+innovation])
    scale.extend([1.]*(len(columns)-len(scale)))
    W=np.stack(columns,axis=1)
    result=np.vstack((mid@W,scale,W))
    require(np.isfinite(result).all(),"Invalid assignment weights")
    extra=axis("paired_z")-left@cov@axis("paired_z")
    projected=extra@cov@extra
    stats=dict(direct_gap=float((direct@diff)/scale[1]),order_gap=float(diff[RAW.index("paired_z")]/scale[5]),
               partial_gap=float((extra@diff)/np.sqrt(max(projected,1.e-10))),
               remaining_variance=float(projected/max(cov[10,10],1.e-10)),
               trials=[len(a),len(b)])
    return result,stats


def calibrate(K,old):
    return linear_rules(*base.trials(K,old,statistics))


class Bank(base.Bank):
    version=SPACE
    shape=(2+len(RAW),len(MODES))
    rules=RULES
    fit=staticmethod(calibrate)

    @staticmethod
    def evidence(z,p,old,cut):
        return (statistics(z,p,old)@cut[2:]-cut[0])/cut[1]

    def verify(self,name,frames,*,space,arm=PRIMARY):
        return super().verify(name,frames,space=space,arm=arm)
