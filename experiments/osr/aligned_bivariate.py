"""Matched whole-device episodes for conditional and joint identity evidence."""
import sys

import numpy as np
from experiments.pamf_phase2_practical.io import require
from . import aligned_cohort as prev,aligned_conditional as conditional
from .aligned_cohort import SHAPE,paired,parent,base

SPACE=prev.SPACE+"-bivariate-v1"
CONTROL=("contrast","conditional","absolute","centered","innovation")
MODES=CONTROL+("matched","single","pooled","diagonal","joint_qda","reversed","given_other")
LINKS=tuple(m for m in MODES if m!="absolute")
ARMS=(("plane_margin","locked_plane")+MODES+tuple(a+"_link" for a in LINKS)
      +tuple("locked_"+a for a in LINKS))
PRIMARY="locked_joint_qda"


def coordinates(scores):
    v=scores[:,:,prev.MODES.index("centered")]
    return np.stack((v,v-scores[:,:,prev.MODES.index("innovation")]),axis=-1)


def episode_indices(n,h,f):
    ids=np.arange(5*n).reshape(n,5)
    enrolled=np.delete(np.arange(n),h)
    return np.delete(ids[enrolled],f,axis=1).ravel(),ids[np.r_[enrolled,h],f]


def episode_table(gram,y,n,h,f):
    """Training removes identity h and position f. Evaluate all probes in this one bank."""
    train,test=episode_indices(n,h,f)
    x=gram[np.ix_(train,train)]
    z=y[train]
    fit=conditional.Regressors(x,z,4)
    norm=prev.cohort(x,z,n-1,4)
    cross=gram[np.ix_(test,train)]
    values,costs=fit.score(cross,y[test])
    return norm.score(values,costs[1]),x,cross


def episode(gram,y,n,h,f):
    raw,_,_=episode_table(gram,y,n,h,f)
    coords=coordinates(raw)
    j=np.arange(n-1)
    return np.stack((coords[j,j],coords[-1]))


def moments(pairs,n):
    obs=pairs.transpose(1,0,2,3).reshape(2,-1,2)
    mu=obs.mean(1)
    z=obs-mu[:,None]
    empirical=z.transpose(0,2,1)@z/z.shape[1]
    target=np.diag(np.diag(empirical.mean(0)))
    cov=(n*empirical+2.*target)/(n+2.)+1.e-10*np.eye(2)
    return mu,cov


def ratios(x,mu,cov):
    diff=x[...,None,:]-mu
    def llr(s):
        det=np.linalg.slogdet(s)[1]
        energy=np.einsum("...ci,cij,...cj->...c",diff,np.linalg.inv(s),diff)+det
        return .5*(energy[...,1]-energy[...,0])
    def marginal(i):
        v=cov[:,i,i]
        energy=diff[...,i]**2/v+np.log(v)
        return .5*(energy[...,1]-energy[...,0])
    full=llr(cov)
    single=marginal(0)
    other=marginal(1)
    shared=llr(np.repeat(cov.mean(0,keepdims=True),2,axis=0))
    flipped=llr(cov*np.array([[1.,-1.],[-1.,1.]]))
    return np.stack((x[...,0],single,shared,single+other,full,flipped,full-other),axis=-1)


def calibrate(gram,fields):
    n=len(fields)
    old,stats=prev.calibrate(gram,fields)
    y=conditional.witness(fields.reshape(-1,*SHAPE))
    pairs=np.stack([episode(gram,y,n,h,f) for h in range(n) for f in range(5)])
    return paired_rule(old,stats,pairs,n)


def paired_rule(old,stats,pairs,n):
    mu,cov=moments(pairs,n)
    scores=ratios(pairs,mu,cov)
    true=scores[:,0].reshape(-1,scores.shape[-1])
    foreign=scores[:,1].max(axis=1)
    cut=(true.mean(0)+foreign.mean(0))*.5
    scale=np.sqrt(.5*(true.var(0)+foreign.var(0))+1.e-10)
    ix=[prev.MODES.index(a) for a in CONTROL]
    calibration=np.column_stack((old[:,ix],np.stack((cut,scale))))
    rho=cov[:,0,1]/np.sqrt(cov[:,0,0]*cov[:,1,1])
    info=dict(episodes=len(pairs),centroids=mu.tolist(),covariance=cov.tolist(),
              correlation=rho.tolist(),control_top=[stats["support_top"][i] for i in ix],
              matched_gap=((true.mean(0)-foreign.mean(0))/scale).tolist())
    return np.r_[mu.ravel(),cov.ravel(),calibration.ravel()],info


class Model(prev.Model):
    modes=MODES

    def __init__(self,bank,fields,rule):
        require(rule.shape==(12+2*len(MODES),) and np.isfinite(rule).all()
                and np.all(rule[-len(MODES):]>0),"Invalid paired calibration")
        self.rule=rule
        self.mu=rule[:4].reshape(2,2)
        self.cov=rule[4:12].reshape(2,2,2)
        require(np.allclose(self.cov,self.cov.transpose(0,2,1)) and
                (np.linalg.eigvalsh(self.cov)>0).all(),"Invalid conditional covariance")
        self.cut,self.scale=rule[12:].reshape(2,-1)
        self.gate=bank.gate
        x=self.gate.gram.mean(0)
        y=conditional.witness(fields.reshape(-1,*SHAPE))
        self.fit=conditional.Regressors(x,y,5)
        self.cohort=prev.cohort(x,y,len(fields),5)

    def margins(self,x,z):
        values,costs=self.fit.score(*self.inputs(x,z))
        raw=self.cohort.score(values,costs[1])
        controls=raw[:,:,[prev.MODES.index(a) for a in CONTROL]]
        scores=np.concatenate((controls,ratios(coordinates(raw),self.mu,self.cov)),axis=2)
        return (scores-self.cut)/self.scale

    def deployed(self,x,z,j):
        return self.margins(x[None],z[None])[0,j,MODES.index("joint_qda")]


def update(previous,plane,z):
    return base.update(previous,plane,z,modes=MODES,linked=LINKS,arms=ARMS)


class Bank(prev.Bank):
    verifier="aligned_bivariate"
    space=SPACE
    arms=ARMS
    model_type=Model
    combine=staticmethod(update)

    def fit_rule(self,bank,fields):
        return calibrate(bank.gate.gram.mean(0),fields)

    def make_model(self,bank,fields,rule):
        return Model(bank,fields,rule)


if __name__=="__main__":
    base.run(*sys.argv[1:],bank_type=Bank)
