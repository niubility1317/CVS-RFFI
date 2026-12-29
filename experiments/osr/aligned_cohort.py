"""Use other claims of the same observation to estimate shared fluctuations."""
import sys

import numpy as np
from experiments.pamf_phase2_practical.io import require
from . import aligned_conditional as prev
from .aligned_conditional import SHAPE,paired,parent,base

SPACE=prev.SPACE+"-cohort-v1"
MODES=("contrast","conditional","absolute","centered","mean","strongest",
       "innovation","rotated","opposite","between","profile","other_profile")
LINKS=tuple(a for a in MODES if a!="absolute")
ARMS=(("plane_margin","locked_plane")+MODES+tuple(a+"_link" for a in LINKS)
      +tuple("locked_"+a for a in LINKS))
PRIMARY="locked_innovation"


def positions(gram,y,n,k):
    """Disjoint test position and training positions for every identity simultaneously."""
    ix=np.arange(n*k).reshape(n,k)
    for f in range(k):
        keep=np.delete(ix,f,axis=1).ravel()
        x=gram[np.ix_(keep,keep)]
        held=ix[:,f]
        fit=prev.Regressors(x,y[keep],k-1)
        values,costs=fit.score(gram[np.ix_(held,keep)],y[held])
        yield x,y[keep],values,costs[1]


def precision(cov):
    return np.linalg.inv(cov+np.eye(len(cov))*max(np.trace(cov)/len(cov),1.e-10))


def innovation(cov):
    # Each column is e_j minus the ridge regression of score j on its other scores.
    p=precision(cov)
    return p/p.diagonal()


class Cohort:
    def __init__(self,profiles):
        # Each position contains one held-out observation per transmitter.
        k,n,m=profiles.shape
        require(k in (4,5) and n==m and n>=3 and np.isfinite(profiles).all(),
                "Expected complete held score profiles")
        mu=profiles.mean(0)
        self.center=mu.mean(0)
        delta=mu-self.center
        residual=(profiles-mu).reshape(-1,n)
        self.within=residual.T@residual/(n*(k-1))
        self.between=delta.T@delta/(n-1)
        self.coef=innovation(self.within)
        self.device=innovation(self.between)
        self.rotated=self.coef.copy()
        for j in range(n):
            other=np.flatnonzero(np.arange(n)!=j)
            self.rotated[other,j]=np.roll(self.coef[other,j],(n-1)//2)
        # Equal-prior common-covariance discriminant directions. The off-name
        # control drops the tested coordinate from both the fit and the score.
        self.profile=precision(self.within)@delta.T
        self.other=self.profile-self.coef*self.profile.diagonal()
        np.fill_diagonal(self.other,0.)

    def score(self,values,w):
        r=values[:,:,prev.MODES.index("conditional")]
        v=r-self.center
        mean=v-(v.sum(1,keepdims=True)-v)/(v.shape[1]-1)
        best=np.argmax(v,axis=1)
        high=np.partition(v,-2,axis=1)[:,-2:]
        strongest=v-high[:,1:]
        i=np.arange(len(v))
        strongest[i,best]=v[i,best]-high[:,0]
        clean=v@self.coef
        return np.stack((values[:,:,0],r,-np.log(w+1.e-10),v,mean,strongest,
                         clean,v@self.rotated,2*v-clean,v@self.device,
                         v@self.profile,v@self.other),axis=2)


def cohort(gram,y,n,k):
    column=prev.MODES.index("conditional")
    return Cohort(np.stack([a[:,:,column] for _,_,a,_ in positions(gram,y,n,k)]))


def calibrate(gram,fields):
    n=len(fields)
    require(fields.shape==(n,5,*SHAPE) and gram.shape==(5*n,5*n),"Incomplete five-shot enrollment")
    y=prev.witness(fields.reshape(-1,*SHAPE))
    folds=[]
    for x,support,values,w in positions(gram,y,n,5):
        # Outer probes do not enter the cohort centering, covariance or directions.
        inner=cohort(x,support,n,4)
        folds.append(inner.score(values,w))
    scores=np.concatenate(folds)
    i,label=np.arange(n*5),np.tile(np.arange(n),5)
    pos=scores[i,label].copy()
    scores[i,label]=-np.inf
    rival=scores.max(1)
    cut=(pos.mean(0)+rival.mean(0))*.5
    scale=np.sqrt(.5*(pos.var(0)+rival.var(0))+1.e-10)
    desc=dict(support_top=((pos>rival)+.5*(pos==rival)).mean(0).tolist(),
              support_gap=((pos-rival).mean(0)/scale).tolist())
    return np.stack((cut,scale)),desc


class Model(prev.Model):
    modes=MODES

    def __init__(self,bank,fields,rule):
        require(rule.shape==(2,len(MODES)) and np.isfinite(rule).all() and np.all(rule[1]>0),
                "Invalid cohort calibration")
        self.rule=rule
        self.gate=bank.gate
        x=self.gate.gram.mean(0)
        y=prev.witness(fields.reshape(-1,*SHAPE))
        self.fit=prev.Regressors(x,y,5)
        self.cohort=cohort(x,y,len(fields),5)

    def margins(self,x,z):
        values,costs=self.fit.score(*self.inputs(x,z))
        return (self.cohort.score(values,costs[1])-self.rule[0])/self.rule[1]

    def deployed(self,x,z,j):
        return self.margins(x[None],z[None])[0,j,MODES.index("innovation")]


def update(previous,plane,z):
    return base.update(previous,plane,z,modes=MODES,linked=LINKS,arms=ARMS)


class Bank(prev.Bank):
    verifier="aligned_cohort"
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
