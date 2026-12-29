"""Compare heavy tails with a shared outlying component on identical support moments."""
from math import lgamma
import numpy as np

from experiments.pamf_phase2_practical.io import require
from . import three_state_verifier as model
from .three_state_verifier import base

SPACE="osr-predictive-tail-v1"
MODES=("uniform","direct","mixture","merged","flat","top","right_given_known",
       "student","student_right","same_cov","by_count","wide","temperature",
       "shared","open_background","known_t","foreign_t","flat_t","top_t","t_guard")
RULES=tuple(action+"_"+key for action in base.POLICIES for key in MODES)
ARMS=base.REFERENCE+MODES+RULES
PRIMARY="birth_student"


def log_t(x,mu,scale,nu):
    """Normalized multivariate t density. scale is the dispersion, not the covariance."""
    d=x.shape[-1]
    offset=x[...,None,:]-mu
    sign,det=np.linalg.slogdet(scale)
    require(nu>0 and (sign>0).all(),"Invalid t dispersion")
    r2=np.einsum("...ki,kij,...kj->...k",offset,np.linalg.inv(scale),offset)
    norm=lgamma((nu+d)*.5)-lgamma(nu*.5)-.5*d*np.log(nu*np.pi)
    return norm-.5*det-.5*(nu+d)*np.log1p(r2/nu)


def pooled(mu,cov,p):
    """Mean and total covariance of the equal-prior known/foreign experiment."""
    weights=np.array([p,1.-p,1.])*.5
    center=weights@mu
    offset=mu-center
    total=np.einsum("k,kij->ij",weights,cov)+(offset.T*weights)@offset
    return center[None],total[None]


def robust(x,mu,cov,rate,n):
    g=model.densities(x,mu,cov)-.5*x.shape[-1]*np.log(2.*np.pi)
    ratio=lambda f:model.combine(f,rate)[0]
    t=log_t(x,mu,cov,4.)
    score,a,b=model.combine(t,rate)
    conditional=a-b+np.log(rate/(1.-rate))
    bg=log_t(x,*pooled(mu,cov,rate),4.)
    contaminant=np.logaddexp(g+np.log(n),bg)-np.log(n+1.)
    open_case=np.concatenate((g[...,:2],contaminant[...,2:]),axis=-1)
    known_t=np.concatenate((t[...,:2],g[...,2:]),axis=-1)
    foreign_t=np.concatenate((g[...,:2],t[...,2:]),axis=-1)
    return np.stack((score,conditional,ratio(log_t(x,mu,.5*cov,4.)),
                     ratio(log_t(x,mu,cov,n-1.)),ratio(model.densities(x,mu,2.*cov)),
                     .5*ratio(g),ratio(contaminant),ratio(open_case),
                     ratio(known_t),ratio(foreign_t)),axis=-1)


class Bank(model.Bank):
    version=SPACE
    rules=RULES

    @staticmethod
    def evidence(z,p,old,cut):
        raw=model.Bank.evidence(z,p,old,cut)
        controls=raw[:,:,[model.MODES.index(k) for k in MODES[:7]]]
        x=model.features(z)
        prior,mu,cov=model.unpack(cut)
        extra=robust(x,mu[0],cov[0],prior[0],z.shape[-1])
        flat=model.combine(log_t(x,mu[2],cov[2],4.),prior[0])[0]
        top=model.combine(log_t(x,mu[1],cov[1],4.),prior[1])[0]
        guard=model.protect(controls[...,0],extra[...,0])
        result=np.concatenate((controls,extra,np.stack((flat,top,guard),axis=-1)),axis=-1)
        require(np.isfinite(result).all() and result.shape==(len(z),z.shape[2],len(MODES)),
                "Bad robust score table")
        return result

    def verify(self,name,frames,*,space,arm=PRIMARY):
        return super().verify(name,frames,space=space,arm=arm)
