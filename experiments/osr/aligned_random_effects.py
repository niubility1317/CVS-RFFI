"""A conditional two-covariance verifier for matched raw/restored spectral witnesses."""
import sys

import numpy as np

from experiments.pamf_phase2_practical.io import require
from . import aligned_tangent as prev, aligned_conditional as cond
from .aligned_tangent import SHAPE,paired,parent,base,agg,quality,vector

SPACE=prev.SPACE+"-random-effects-v1"
DIRECT=("contrast","conditional","tangent","predictive","unadjusted","two_paths","raw_only",
        "dura_only","displaced_dura","shuffled_ids","cross_term","probe_term","prototype_term",
        "single_shot","uncorrected","path_difference")
MODES=DIRECT+("mean_other",)+quality.CHECKS
UNIONS=("conditional","tangent","predictive","unadjusted","two_paths")
ROUTES=DIRECT+("mean_other",)+tuple(a+"_union" for a in UNIONS[1:])
ARMS=(("plane_margin","locked_plane")+MODES+tuple(k+"_link" for k in ROUTES)
      +tuple("locked_"+k for k in ROUTES))
PRIMARY="locked_predictive"
SIZE=agg.SIZE+6+2*len(DIRECT)


def coordinates(y):
    v=vector(y)
    return np.concatenate((v[:,0],v[:,1]),axis=-1)


def coefficients(lam,m,k):
    # In within-whitened coordinates the residual variance is one.
    gain=k*lam/(1.+k*lam)
    mean=gain*m
    v1=1.+gain/k
    v0=1.+lam
    return mean/v1,.5*(1./v0-1./v1),.5*(np.log(v0/v1)-mean**2/v1)


class Predictor:
    def __init__(self,x,reference,k,*,subtract_noise=True):
        d,shots,f,p=x.shape
        require(x.shape[1]==k and d>=2 and reference.shape==(f,p),"Bad population")
        mu=x.mean(1)
        self.center=mu.mean(0)
        e=x-mu[:,None]
        b=mu-self.center
        within=np.einsum("dkfi,dkfj->fij",e,e)/(d*(shots-1))
        between=np.einsum("dfi,dfj->fij",b,b)/(d-1)
        W=(d*within+within.trace(axis1=1,axis2=2)[:,None,None]*np.eye(p))/(d+p)+1.e-9*np.eye(p)
        s,u=np.linalg.eigh(W)
        inv=u/np.sqrt(s)[:,None,:]
        B=between-within/k if subtract_noise else between
        val,axes=np.linalg.eigh(inv.swapaxes(-2,-1)@B@inv)
        self.lam=np.maximum(val,0.)
        self.matrix=inv@axes
        self.m=self.project(reference[None])[0]
        self.coef=coefficients(self.lam,self.m,k)

    def project(self,q):
        return np.einsum("bfi,fij->bfj",q-self.center,self.matrix)

    def parts(self,q,k=None):
        v=self.project(q)
        a,b,c=self.coef if k is None else coefficients(self.lam,self.m,k)
        return np.column_stack(((v*a).sum((1,2)),(v*v*b).sum((1,2)),np.full(len(v),c.sum())))

    def score(self,q):
        return self.parts(q).sum(1)


def move(x):
    # Shift restored frequencies within each signed half-band, leaving raw intact.
    v=x[...,3:].reshape(*x.shape[:-2],2,20,3)
    return np.concatenate((x[...,:3],np.roll(v,10,axis=-2).reshape(x[...,3:].shape)),axis=-1)


def difference(x):
    return (x[...,3:]-x[...,:3])/np.sqrt(2.)


class Evidence:
    def __init__(self,K,y,k):
        self.fit=cond.Regressors(K,y,k)
        self.n=self.fit.n
        self.plans=[]
        coords=coordinates(y)
        for j in range(self.n):
            slope=self.fit.models[j][1]
            corrected=coords-coordinates((K@slope).reshape(y.shape))
            def split(v):
                grouped=v.reshape(self.n,k,40,6)
                return np.delete(grouped,j,axis=0),grouped[j].mean(0)
            raw,ref=split(coords)
            x,m=split(corrected)
            d=len(x)
            mixed=x[(np.arange(d)[:,None]+np.arange(k))%d,np.arange(k)]
            self.plans.append((Predictor(x,m,k),Predictor(raw,ref,k),
                               Predictor(x[...,:3],m[...,:3],k),Predictor(x[...,3:],m[...,3:],k),
                               Predictor(move(x),move(m),k),Predictor(mixed,m,k),
                               Predictor(x,m,k,subtract_noise=False),Predictor(difference(x),difference(m),k)))
        means=coords.reshape(self.n,k,40,2,3).mean(1)
        self.axes=base.unit(means.sum(0)-means)

    def inputs(self,cross,y,j):
        return coordinates(y)-coordinates((cross@self.fit.models[j][1]).reshape(y.shape))

    def controls(self,cross,y,j):
        a,b,*_=self.fit.predictions(cross,j)
        def energy(v):
            e=y-v.reshape(y.shape)
            z=vector(e)
            axis=self.axes[j].transpose(1,0,2)
            norm=(3.-(axis*axis).sum(-1)).mean(1)/3.
            prior=norm/40.+1.e-10
            tangent=(((z*z).sum(-1)*(1.+prior[:,None])-(z*axis).sum(-1)**2).sum(-1)
                     /(norm+prior)).sum(-1)
            return np.column_stack(((e*e).sum((1,2,3)),np.maximum(tangent,0.)))
        return np.log(energy(b)+1.e-10)-np.log(energy(a)+1.e-10)

    def claim(self,cross,y,j):
        full,plain,raw,dura,moved,sham,bias,diff=self.plans[j]
        q=self.inputs(cross,y,j)
        parts=full.parts(q)
        controls=self.controls(cross,y,j)
        r,t=raw.score(q[...,:3]),dura.score(q[...,3:])
        return np.column_stack((controls,parts.sum(1),plain.score(coordinates(y)),r+t,r,t,moved.score(move(q)),
                                sham.score(q),parts,full.parts(q,1).sum(1),bias.score(q),diff.score(difference(q))))

    def score(self,cross,y):
        control=base.response(self.fit.cos,y)
        values=np.stack([self.claim(cross,y,j) for j in range(self.n)],axis=1)
        return np.concatenate((control[:,:,None],values),axis=2)


class Model(prev.Model):
    modes=MODES
    evidence=Evidence
    direct=DIRECT
    size=SIZE

    def deployed(self,x,z,j):
        cross,y=self.inputs(x[None],z[None])
        value=self.fit.plans[j][0].score(self.fit.inputs(cross,y,j))[0]
        k=DIRECT.index("predictive")
        return (value-self.cut[k])/self.scale[k]


def update(history,plane,z,*,modes=MODES,direct_names=DIRECT,unions=UNIONS,routes=ROUTES,arms=ARMS):
    require(z.shape==(*plane.shape,len(modes)) and np.isfinite(z).all() and np.isfinite(plane).all(),
            "Invalid random effects scores")
    direct=plane[...,None]+np.tanh(.5*z[:,:,:len(direct_names)])
    other=np.tanh(.5*z[:,:,len(direct_names):len(direct_names)+1])
    local=np.concatenate((direct,np.maximum(direct[:,:,[direct_names.index(a) for a in unions]],other)),axis=2)
    locked=np.concatenate((plane[:,:,None],local),axis=2)
    if history is not None:
        n=history.shape[1]
        require(history.shape==(len(z),n,len(arms)) and n<plane.shape[1],"Wrong prefix")
        cols=[arms.index("locked_"+name) for name in ("plane",*routes)]
        locked[:,:n]=np.minimum(locked[:,:n],history[:,:,cols])
    return np.concatenate((plane[:,:,None],locked[:,:,:1],z,local,locked[:,:,1:]),axis=2)


class Bank(cond.Bank):
    verifier="aligned_random_effects"
    space=SPACE
    arms=ARMS
    model_type=Model
    combine=staticmethod(update)

    def fit_rule(self,bank,fields):
        return prev.calibrate(bank.gate.gram.mean(0),fields,bank.gate.bank,evidence=Evidence)

    def make_model(self,bank,fields,rule):
        return Model(bank,fields,rule)


if __name__=="__main__":
    base.run(*sys.argv[1:],bank_type=Bank)
