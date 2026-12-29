"""Reliability of a noisy two-component complex direction at each inactive tone."""
import sys
import numpy as np
from experiments.pamf_phase2_practical.io import require

from . import aligned_conditional as prev,aligned_aggregate as agg,aligned_difficulty as quality
from .aligned_conditional import SHAPE,paired,parent,base,contrasts

SPACE=agg.SPACE+"-precision-v1"
WEIGHTED=("precision","query_weight","support_weight","population","moved","inverted",
          "raw_weight","restored_weight")
DIRECT=("contrast","conditional")+WEIGHTED+("shrunk","shrunk_moved","energy")
MODES=DIRECT+("mean_other","rho_raw","rho_restored")+quality.CHECKS
AUX=("mean_other","precision_union","shrunk_union")
ROUTES=DIRECT+AUX
ARMS=(("plane_margin","locked_plane")+MODES+tuple(a+"_link" for a in ROUTES)
      +tuple("locked_"+a for a in ROUTES))
PRIMARY="locked_precision"
SIZE=agg.SIZE+6+2*len(DIRECT)


def attenuation(lam):
    """E[K/(K+2)], K~Poisson(lam), with the continuous limit at zero."""
    z=np.maximum(lam,1.e-3)
    small=lam*(1./3.+lam*(-1./12.+lam*(1./60.-lam/360.)))
    return np.where(lam<1.e-3,small,1.-2.*(1.+np.expm1(-z)/z)/z)


def reliability(z):
    # Leave out the measured frequency from its own noise-floor estimate.
    power=abs(z)**2
    early=power[...,0]
    n=early.shape[-1]
    keep=np.broadcast_to(np.arange(n),(n,n))[~np.eye(n,dtype=bool)].reshape(n,n-1)
    noise=np.median(early[...,keep],axis=-1)/np.log(2.)
    strength=power.sum(-1)
    # No noise and a nonzero contrast has a well-defined direction.
    lam=np.maximum(np.divide(strength,noise,out=np.zeros_like(noise),where=noise>0)-2.,0.)
    return np.where(noise>0,attenuation(lam),(strength>0).astype(float))


def move(x):
    # Preserve the path and frequency sign and displace a half-band.
    return np.roll(x.reshape(*x.shape[:-1],2,20),10,axis=-1).reshape(x.shape)


def descriptor(fields):
    require(fields.shape[1:]==SHAPE and np.isfinite(fields).all(),"Invalid paired fields")
    z=contrasts(fields[:,:,~base.ACTIVE])
    p=base.project(z)
    t=p.copy()
    t[...,:2]-=.5*p[...,:2].sum(-1,keepdims=True)
    rho=reliability(z)
    return np.concatenate((p,t*rho[...,None],t*move(rho)[...,None],rho[...,None]),axis=-1)


def weight(x):
    # One unit of uniform mass per path. Each path keeps total mass 40.
    a=x+1./x.shape[-1]
    return a/a.mean(-1,keepdims=True)


def weights(q,b,other):
    combined=weight(q*b)
    return np.stack((combined,weight(q),np.broadcast_to(weight(b),q.shape),
                     weight(q*other),move(combined),weight((1.-q)*(1.-b)),
                     np.stack((combined[:,0],np.ones_like(q[:,1])),axis=1),
                     np.stack((np.ones_like(q[:,0]),combined[:,1]),axis=1)),axis=1)


def logratio(w,g):
    return np.log(g+1.e-10)-np.log(w+1.e-10)


class Evidence:
    def __init__(self,K,y,k):
        self.fit=prev.Regressors(K,y,k)
        self.n=self.fit.n
        self.control=base.fit(y[...,:4],self.n,k,True)
        self.avg=y[...,12].reshape(self.n,k,2,40).mean(1)
        self.other=(self.avg.sum(0)-self.avg)/(self.n-1)

    def claim(self,cross,y,j):
        a,b,*_=self.fit.predictions(cross,j)
        e=(y-a.reshape(y.shape))**2
        f=(y-b.reshape(y.shape))**2
        w,g=e[...,:4].sum(-1),f[...,:4].sum(-1)
        factors=weights(y[...,12],self.avg[j],self.other[j])
        weighted=logratio(np.einsum("bapf,bpf->ba",factors,w),
                          np.einsum("bapf,bpf->ba",factors,g))
        def ratio(s):
            return logratio(e[...,s].sum((1,2,3)),f[...,s].sum((1,2,3)))
        return np.column_stack((ratio(slice(4)),weighted,ratio(slice(4,8)),ratio(slice(8,12)),
                                ratio(slice(12,13))))

    def score(self,cross,y):
        original=base.response(self.control,y[...,:4])
        extra=np.stack([self.claim(cross,y,j) for j in range(self.n)],axis=1)
        return np.concatenate((original[:,:,None],extra),axis=2)


def calibrate(K,fields,features):
    n=len(fields)
    old,stats=agg.calibrate(K,fields,features)
    y=descriptor(fields.reshape(-1,*SHAPE))
    ix=np.arange(n*5).reshape(n,5)
    folds=[]
    for f in range(5):
        tr=np.delete(ix,f,axis=1).ravel()
        te=ix[:,f]
        model=Evidence(K[np.ix_(tr,tr)],y[tr],4)
        folds.append(model.score(K[np.ix_(te,tr)],y[te]))
    s=np.concatenate(folds)
    i,j=np.arange(n*5),np.tile(np.arange(n),5)
    correct=s[i,j].copy()
    s[i,j]=-np.inf
    rival=s.max(1)
    cut=.5*(correct.mean(0)+rival.mean(0))
    scale=np.sqrt(.5*(correct.var(0)+rival.var(0))+1.e-10)
    rho=y[...,12]
    sd=np.sqrt(quality.quality(fields.reshape(-1,*SHAPE)).var(0)+1.e-10)
    stats.update(quality_scale=sd.tolist(),rho_mean=rho.mean((0,2)).tolist(),
                 rho_zero=(rho==0).mean((0,2)).tolist(),
                 support_top=((correct>rival)+.5*(correct==rival)).mean(0).tolist())
    return np.r_[old,sd,cut,scale],stats


class Model:
    modes=MODES

    def __init__(self,bank,fields,rule):
        require(rule.shape==(SIZE,) and np.isfinite(rule).all() and (rule[-len(DIRECT):]>0).all()
                and rule[24]>0 and (rule[agg.SIZE:agg.SIZE+6]>0).all(),"Invalid precision rule")
        self.rule=rule
        self.gate=bank.gate
        self.cut,self.scale=rule[agg.SIZE+6:].reshape(2,-1)
        self.fit=Evidence(self.gate.gram.mean(0),descriptor(fields.reshape(-1,*SHAPE)),5)

    def inputs(self,x,z):
        require(x.shape==(len(z),parent.DEPTH,320) and np.isfinite(x).all(),"Missing aligned pair")
        return self.gate.kernel(x,self.gate.bank)[0].mean(0),descriptor(z)

    def margins(self,x,z):
        cross,y=self.inputs(x,z)
        scores=self.fit.score(cross,y)
        t=(scores[:,:,1]-self.rule[4])*self.rule[5]
        b=(t.sum(1,keepdims=True)-t)/(self.fit.n-1)
        b=(b-self.rule[13])/self.rule[24]
        measures=np.column_stack((y[...,12].mean(2),quality.quality(z)))
        check=np.broadcast_to(measures[:,None],(*t.shape,8))
        return np.concatenate(((scores-self.cut)/self.scale,b[...,None],check),axis=2)

    def deployed(self,x,z,j):
        cross,y=self.inputs(x[None],z[None])
        k=DIRECT.index("precision")
        return (self.fit.claim(cross,y,j)[0,k-1]-self.cut[k])/self.scale[k]


def update(history,plane,z):
    require(z.shape==(*plane.shape,len(MODES)) and np.isfinite(z).all() and np.isfinite(plane).all(),
            "Invalid precision evidence")
    direct=plane[...,None]+np.tanh(.5*z[:,:,:len(DIRECT)])
    other=np.tanh(.5*z[:,:,len(DIRECT):len(DIRECT)+1])
    union=np.maximum(direct[:,:,[DIRECT.index(a) for a in ("conditional","precision","shrunk")]],other)
    local=np.concatenate((direct,union),axis=2)
    locked=np.concatenate((plane[:,:,None],local),axis=2)
    if history is not None:
        n=history.shape[1]
        require(history.shape==(len(z),n,len(ARMS)) and n<plane.shape[1],"Wrong prefix")
        cols=[ARMS.index("locked_"+name) for name in ("plane",*ROUTES)]
        locked[:,:n]=np.minimum(locked[:,:n],history[:,:,cols])
    return np.concatenate((plane[:,:,None],locked[:,:,:1],z,local,locked[:,:,1:]),axis=2)


class Bank(prev.Bank):
    verifier="aligned_precision"
    space=SPACE
    arms=ARMS
    model_type=Model
    combine=staticmethod(update)

    def fit_rule(self,bank,fields):
        return calibrate(bank.gate.gram.mean(0),fields,bank.gate.bank)

    def make_model(self,bank,fields,rule):
        return Model(bank,fields,rule)


if __name__=="__main__":
    base.run(*sys.argv[1:],bank_type=Bank)
