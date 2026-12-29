"""Marginalize probe length in the two-covariance verifier by integration on rays."""
import sys
import numpy as np
from scipy.special import gammaln,logsumexp

from . import aligned_random_effects as prev
from .aligned_tangent import calibrate
from .aligned_random_effects import SHAPE,paired,parent,base,agg,quality,cond,coordinates

SPACE=prev.SPACE+"-angular-v1"
CONTROLS=prev.DIRECT[:8]+("cross_term","probe_term","prototype_term")
ANGULAR=("angular","mean_direction","shape","normalized_cross","cosine","angular_plain",
         "angular_separate","angular_displaced","angular_sham","angular_local","local_cosine")
DIRECT=CONTROLS+ANGULAR
MODES=DIRECT+("mean_other",)+quality.CHECKS
UNIONS=("conditional","tangent","predictive","angular","mean_direction","cosine","angular_local")
ROUTES=DIRECT+("mean_other",)+tuple(a+"_union" for a in UNIONS[1:])
ARMS=(("plane_margin","locked_plane")+MODES+tuple(k+"_link" for k in ROUTES)
      +tuple("locked_"+k for k in ROUTES))
PRIMARY="locked_angular"
SIZE=agg.SIZE+6+2*len(DIRECT)
NODES,WEIGHTS=np.polynomial.legendre.leggauss(64)


def log_chi_mgf(t,d):
    """log E exp(t R), R ~ chi_d. Locate the radial mode before quadrature."""
    t=np.asarray(t,dtype=float)[...,None]
    root=np.hypot(t,2.*np.sqrt(d-1.))
    mode=np.where(t>=0.,(t+root)/2.,2.*(d-1.)/(root-t.clip(max=0.)))
    width=mode/np.hypot(mode,np.sqrt(d-1.))
    lo,hi=np.maximum(mode-12.*width,0.),mode+18.*width
    half=(hi-lo)/2.
    r=lo+half*(1.+NODES)
    logp=(d-1.)*np.log(r)+r*(t-.5*r)
    mass=logsumexp(logp,b=WEIGHTS,axis=-1)+np.log(half[...,0])
    return mass-((d/2.-1.)*np.log(2.)+gammaln(d/2.))


def angular(q,lam,m,k,*,local=False):
    """Density ratios per global ray or product of independent six-dimensional rays."""
    if not local:
        q=q.reshape(len(q),-1)
        lam,m=lam.ravel(),m.ravel()
    gain=k*lam/(1.+k*lam)
    mean=gain*m
    v1,v0=1.+gain/k,1.+lam
    a=(q*q/v1).sum(-1)
    b=(q*mean/v1).sum(-1)
    c=(mean*mean/v1).sum(-1)
    e=(q*q/v0).sum(-1)
    d=q.shape[-1]
    valid=a>0
    t=np.divide(b,np.sqrt(a),out=np.zeros_like(a),where=valid)
    cos=np.divide(t,np.sqrt(c),out=np.zeros_like(t),where=c>0)
    mean_score=np.where(valid,log_chi_mgf(t,d)-.5*c,0.)
    ratio=np.divide(e,a,out=np.ones_like(a),where=valid)
    shape=np.where(valid,.5*(np.log(v0/v1).sum(-1)+d*np.log(ratio)),0.)
    return np.stack((mean_score+shape,mean_score,shape,t,cos),axis=-1)


def direction(plan,x,k,*,local=False):
    return angular(plan.project(x),plan.lam,plan.m,k,local=local)


class Evidence(prev.Evidence):
    def claim(self,cross,y,j):
        original=super().claim(cross,y,j)
        controls=original[:,[prev.DIRECT.index(name)-1 for name in CONTROLS[1:]]]
        full,plain,raw,dura,moved,sham,*_=self.plans[j]
        q=self.inputs(cross,y,j)
        k=self.fit.k
        a=direction(full,q,k)
        b=direction(plain,coordinates(y),k)[:,0]
        r=direction(raw,q[...,:3],k)[:,0]+direction(dura,q[...,3:],k)[:,0]
        s=direction(moved,prev.move(q),k)[:,0]
        t=direction(sham,q,k)[:,0]
        per=direction(full,q,k,local=True)
        return np.column_stack((controls,a,b,r,s,t,per[:,:,0].sum(1),per[:,:,4].mean(1)))


class Model(prev.Model):
    modes=MODES
    evidence=Evidence
    direct=DIRECT
    size=SIZE

    def deployed(self,x,z,j):
        cross,y=self.inputs(x[None],z[None])
        plan=self.fit.plans[j][0]
        value=direction(plan,self.fit.inputs(cross,y,j),self.fit.fit.k)[0,0]
        k=DIRECT.index("angular")
        return (value-self.cut[k])/self.scale[k]


def update(history,plane,z):
    return prev.update(history,plane,z,modes=MODES,direct_names=DIRECT,unions=UNIONS,routes=ROUTES,arms=ARMS)


class Bank(cond.Bank):
    verifier="aligned_angular"
    space=SPACE
    arms=ARMS
    model_type=Model
    combine=staticmethod(update)

    def fit_rule(self,bank,fields):
        return calibrate(bank.gate.gram.mean(0),fields,bank.gate.bank,evidence=Evidence)

    def make_model(self,bank,fields,rule):
        return Model(bank,fields,rule)


if __name__=="__main__":
    base.run(*sys.argv[1:],bank_type=Bank)
