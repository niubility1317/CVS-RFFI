"""OSR verification using two support-only predictions of the same packet's spectrum."""
import sys

import numpy as np
from scipy.linalg import solve

from experiments.pamf_phase2_practical.io import require
from . import aligned_projective as base
from .aligned_bands import contrasts
from .aligned_projective import ACTIVE,SHAPE,paired,parent,project

SPACE=base.SPACE+"-conditional-v1"
MODES=("contrast","distance","plain","motion","background","conditional","mismatched",
       "opposite","signed_gap")
LINKS=("contrast","plain","motion","background","conditional","mismatched","opposite","signed_gap")
ARMS=(("plane_margin","locked_plane")+MODES+tuple(a+"_link" for a in LINKS)
      +tuple("locked_"+a for a in LINKS))
PRIMARY="locked_conditional"


def witness(z):
    require(z.shape[1:]==SHAPE and np.isfinite(z).all(),"Invalid paired fields")
    return project(contrasts(z[:,:,~ACTIVE]))


def ridge(K,Y,L,df):
    """For training rows LX and responses LY return the dual operator before K(q,X)."""
    G=L@K@L.T
    penalty=max(float(G.trace())/df,1.e-9)
    return L.T@solve(G+penalty*np.eye(len(L)),L@Y,assume_a="pos")


def sq(x):
    return np.einsum("...i,...i->...",x,x)


class Regressors:
    """Neither conditional slope uses a single record of its own claimant."""
    def __init__(self,K,Y,k):
        size=len(K)
        n=size//k
        require(n>=3 and k in (3,4,5) and size==n*k and K.shape==(size,size)
                and len(Y)==size and np.isfinite(K).all() and np.isfinite(Y).all(),
                "Expected complete three- to five-shot support blocks")
        self.k=k
        self.n=n
        self.cos=base.fit(Y,n,k,True)
        y=Y.reshape(size,-1)
        mu=np.repeat(np.eye(n),k,axis=1)/k
        residual=np.eye(size)-np.repeat(mu,k,axis=0)
        center=np.eye(n-1)-np.ones((n-1,n-1))/(n-1)
        self.targets=mu@y
        self.models=[]
        for j in range(n):
            other=np.arange(n)!=j
            population=mu[other].mean(0)
            W=ridge(K,y,residual[np.repeat(other,k)],(n-1)*(k-1))
            B=ridge(K,y,center@mu[other],n-2)
            self.models.append((mu[j]@K,W,population@y,population@K,B))

    def predictions(self,cross,j):
        own_x,W,background,bg_x,B=self.models[j]
        variation=(cross-own_x)@W
        innovation=(cross-bg_x)@B
        return self.targets[j]+variation,background+innovation,variation,background

    def errors(self,cross,y,j):
        own,null,variation,background=self.predictions(cross,j)
        direct=y-self.targets[j]
        residual=y-background
        # Mean response under a uniformly chosen other packet within every class:
        # the expected response of centered Y_i is -Y_i/(k-1).
        return (sq(direct),sq(y-own),sq(residual),sq(y-null),
                sq(direct+variation/(self.k-1)),sq(direct+variation),sq(own-null))

    def score(self,cross,Y):
        require(cross.shape==(len(Y),self.n*self.k) and np.isfinite(cross).all(),
                "Unmatched support kernel")
        y=Y.reshape(len(Y),-1)
        costs=np.stack([self.errors(cross,y,j) for j in range(self.n)],axis=2)
        a,w,b,g,m,o,sep=costs
        la,lw,lb,lg,lm,lo=np.log(costs[:6]+1.e-10)
        data=np.stack((base.response(self.cos,Y),-la,lb-la,lb-lw,lg-la,lg-lw,lg-lm,lg-lo,
                       (g-w)/np.sqrt(sep+1.e-10)),axis=2)
        return data,costs

    def one(self,cross,Y,j):
        _,w,_,g,*_=self.errors(cross,Y.reshape(1,-1),j)
        return float(np.log(g[0]+1.e-10)-np.log(w[0]+1.e-10))


def held_banks(gram,fields):
    """Predict each of the five positions after removing it from every device."""
    n=len(fields)
    require(fields.shape==(n,5,*SHAPE) and gram.shape==(5*n,5*n),"Incomplete five-shot enrollment")
    ix=np.arange(n*5).reshape(n,5)
    y=witness(fields.reshape(-1,*SHAPE))
    for f in range(5):
        keep=np.delete(ix,f,axis=1).ravel()
        q=ix[:,f]
        fit=Regressors(gram[np.ix_(keep,keep)],y[keep],4)
        yield fit,gram[np.ix_(q,keep)],y[q]


def held_positions(gram,fields):
    for fit,cross,y in held_banks(gram,fields):
        yield fit.score(cross,y)


def calibrate(gram,fields):
    n=len(fields)
    responses,diagnostics=[],[]
    for values,costs in held_positions(gram,fields):
        responses.append(values)
        diagnostics.append(costs[:,np.arange(n),np.arange(n)])
    data=np.concatenate(responses)
    i,label=np.arange(n*5),np.tile(np.arange(n),5)
    correct=data[i,label].copy()
    data[i,label]=-np.inf
    rival=data.max(1)
    cut=.5*(correct.mean(0)+rival.mean(0))
    scale=np.sqrt(.5*(correct.var(0)+rival.var(0))+1.e-10)
    err=np.concatenate(diagnostics,axis=1)
    info=dict(support_top=((correct>rival)+.5*(correct==rival)).mean(0).tolist(),
              own_error=err[0].mean().item(),motion_error=err[1].mean().item(),
              background_error=err[2].mean().item(),conditional_error=err[3].mean().item(),
              mismatch_error=err[4].mean().item(),reverse_error=err[5].mean().item())
    return np.stack((cut,scale)),info


class Model:
    modes=MODES
    def __init__(self,bank,fields,rule):
        require(rule.shape==(2,len(MODES)) and np.isfinite(rule).all() and np.all(rule[1]>0),
                "Invalid conditional rules")
        self.gate=bank.gate
        self.rule=rule
        self.fit=Regressors(self.gate.gram.mean(0),witness(fields.reshape(-1,*SHAPE)),5)

    def inputs(self,x,z):
        require(x.shape==(len(z),parent.DEPTH,320) and np.isfinite(x).all(),"Missing aligned pair")
        return self.gate.kernel(x,self.gate.bank)[0].mean(0),witness(z)

    def margins(self,x,z):
        raw,_=self.fit.score(*self.inputs(x,z))
        return (raw-self.rule[0])/self.rule[1]

    def deployed(self,x,z,j):
        v=self.fit.one(*self.inputs(x[None],z[None]),j)
        index=MODES.index("conditional")
        return (v-self.rule[0,index])/self.rule[1,index]


def update(previous,plane,z):
    return base.update(previous,plane,z,modes=MODES,linked=LINKS,arms=ARMS)


class Bank(base.Bank):
    verifier="aligned_conditional"
    space=SPACE
    arms=ARMS
    model_type=Model
    needs_features=True
    combine=staticmethod(update)

    def fit_rule(self,bank,fields):
        return calibrate(bank.gate.gram.mean(0),fields)

    def make_model(self,bank,fields,rule):
        return Model(bank,fields,rule)

    def claim_correction(self,model,feature,fields,j):
        return model.deployed(feature,fields,j)


if __name__=="__main__":
    base.run(*sys.argv[1:],bank_type=Bank)
