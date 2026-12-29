"""Monotone membership scores learned by exchanging probes or by exchanging galleries."""
import sys
from itertools import combinations

import numpy as np
from scipy.special import expit,logsumexp

from experiments.pamf_phase2_practical.io import require
from . import aligned_membership as prev,aligned_hard_pairs as pairs
from .aligned_membership import offsets,angular,base,cond,parent,paired,SHAPE,quality,INDEX,rank_weights
from .named_plane import Constraints

SPACE=prev.SPACE+"-monotone-v1"
LEARNED=("monotone","same_probe","ordinary","easy","signed","signed_probe","equal","top",
         "nonleading","arithmetic","tangent_mix","conditional_mix","guard")
POOLS=prev.POOLS+LEARNED
MODES=POOLS+quality.CHECKS
ARMS=prev.CONTROLS+MODES+tuple("locked_"+k for k in POOLS)+tuple("current_"+k for k in POOLS)
PRIMARY="locked_monotone"
D=8
SIZE=len(LEARNED)*(D+1)


def primitives(s,sim,center,params):
    """Increasing in each conditional and tangent score when the six-view order is fixed."""
    n=sim.shape[1]
    ranks=rank_weights(sim)
    shift,slope=params
    evidence=(s-ranks@center-.5*shift)*np.maximum(slope,0.)
    first=ranks[:,:,0]
    rest=1.-first
    def logged(weights):
        return logsumexp(evidence,b=weights[:,:,None],axis=1)-np.log(weights.sum(1,keepdims=True))
    return np.column_stack((logsumexp(evidence,axis=1)-np.log(n),logged(first),logged(rest),
                            evidence.mean(1)))


def simplex_fit(diff,weight,n,*,signed=False):
    """Solve the equality-constrained ridge problem on all nonempty simplex faces."""
    d=diff.shape[1]
    w=weight/weight.sum()
    H=(diff.T*w)@diff+np.eye(d)/n
    b=w@diff+np.full(d,1./(n*d))
    best=np.inf
    for width in ([d] if signed else range(1,d+1)):
        for js in combinations(range(d),width):
            idx=list(js)
            x,y=np.linalg.solve(H[np.ix_(idx,idx)],np.column_stack((b[idx],np.ones(width)))).T
            v=x-y*((x.sum()-1.)/y.sum())
            if not signed and v.min()<-1.e-10:
                continue
            candidate=np.zeros(d)
            candidate[idx]=v if signed else np.maximum(v,0.)
            candidate/=candidate.sum()
            loss=candidate@(H@candidate-2*b)
            if loss<best:
                best,result=loss,candidate
    require(np.isfinite(best),"No finite mixture fit")
    return result


def comparisons(x,gate,same_probe=False):
    # x[i,f,h] is probe (h,f) with device i removed.
    n=len(x)
    i,h=np.where(~np.eye(n,dtype=bool))
    absent=h if same_probe else i
    return (x[i,:,h].reshape(-1,D),x[absent,:,absent].reshape(-1,D),
            gate[i,:,h].ravel(),gate[absent,:,absent].ravel())


def fit_mixtures(x,gate):
    n=len(x)
    a,b,g,h=comparisons(x,gate)
    c,d,u,v=comparisons(x,gate,True)
    hard=expit(-g)*expit(-h)
    swap=expit(-u)*expit(-v)
    w=simplex_fit(a-b,hard,n)
    other=simplex_fit(c-d,swap,n)
    def fixed(idx):
        z=np.zeros(D)
        z[idx]=1./len(idx)
        return z
    slopes=[w,other,simplex_fit(a-b,np.ones(len(a)),n),
            simplex_fit(a-b,expit(g)*expit(h),n),simplex_fit(a-b,hard,n,signed=True),
            simplex_fit(c-d,swap,n,signed=True),np.full(D,1./D),
            fixed([2,3]),fixed([4,5]),fixed([6,7]),fixed([1,3,5,7]),fixed([0,2,4,6]),w]
    rules=np.column_stack((slopes,np.zeros(len(LEARNED))))
    order=np.argsort(b@w)
    cum=hard[order].cumsum()/hard.sum()
    limit=(b@w)[order[np.searchsorted(cum,.9)]]
    # A strict upper tail also rejects atoms exactly at the weighted support quantile.
    rules[-1,-1]=-max(0.,limit+1.e-10)
    def diagnostics(positive,foreign,weights):
        weights=weights/weights.sum()
        margin=lambda z:z@rules[:,:D].T+rules[:,D]
        p,f=margin(positive),margin(foreign)
        return dict(win=(weights@((p>f)+.5*(p==f))).tolist(),
                    hit=(weights@(p>=0)).tolist(),alien=(weights@(f>=0)).tolist())
    return rules,dict(gallery=diagnostics(a,b,hard),exchange=diagnostics(c,d,swap),
                      mixture=w.tolist(),probe_mixture=other.tolist(),
                      signed=rules[4].tolist(),limit=float(-rules[-1,-1]))


def enrollment(bank,fields,rule):
    n=len(bank.names)
    cut,scale=rule[-2*len(angular.DIRECT):].reshape(2,-1)[:,INDEX]
    w=bank.gate.params[f"plane_margin_{n}"]
    gates=np.empty((n,5,n))
    signals=np.empty((n,5,n,n-1,2))
    similarity=np.empty((n,5,n,n-1))
    trials=[]
    y=cond.witness(fields.reshape(-1,*SHAPE))
    for trial,i,f,s,z,G,cross,diag in prev.episodes(bank.gate.gram,y,full=True):
        trials.append(trial)
        extra=Constraints(G,4).scores(cross,diag)
        gates[i,f]=pairs.proxy(np.concatenate((z,extra),axis=1),(s-cut)/scale,w)
        signals[i,f],similarity[i,f]=s,z.mean(1)
    pos,rank,neg,other=(np.stack(col).reshape(-1,*col[0].shape[1:]) if j<2 else np.stack(col)
                        for j,col in enumerate(zip(*trials,strict=True)))
    old,stats=prev.calibrate(pos,rank,neg,other)
    center=np.einsum("bjr,bjc->rc",other,neg)/len(neg)
    x=primitives(signals.reshape(-1,n-1,2),similarity.reshape(-1,n-1),
                 center,old[-8:-4].reshape(2,2)).reshape(n,5,n,D)
    learned,info=fit_mixtures(x,gates)
    return np.r_[rule,old,learned.ravel()],dict(stats,**info)


def combine(history,plane,z,model,sim):
    s=z[:,:,INDEX]*model.scale+model.cut
    scores=model.evaluate(s,sim)
    more=np.broadcast_to(scores[:,None],(*plane.shape,len(LEARNED)))
    return prev.combine(history,plane,z,model,sim,more=more,pool_names=POOLS,arms=ARMS)


class Model(prev.Model):
    modes=MODES
    def __init__(self,bank,fields,rule):
        super().__init__(bank,fields,rule[:-SIZE])
        self.learned=rule[-SIZE:].reshape(len(LEARNED),D+1)
        require(np.isfinite(self.learned).all() and (self.learned[0,:D]>=0.).all()
                and np.isclose(self.learned[0,:D].sum(),1.),"Invalid monotone coefficients")
        self.rule=rule
        self.fit_gate=bank.gate

    def evaluate(self,s,sim):
        n=sim.shape[1]
        center=self.extra[n:3*n].reshape(n,2)
        x=primitives(s,sim,center,self.extra[-8:-4].reshape(2,2))
        return x@self.learned[:,:D].T+self.learned[:,D]


class Bank(prev.Bank):
    verifier="aligned_monotone"
    space=SPACE
    arms=ARMS
    model_type=Model
    combine=staticmethod(combine)

    def fit_rule(self,bank,fields):
        rule,stats=angular.Bank.fit_rule(self,bank,fields)
        rule,info=enrollment(bank,fields,rule)
        return rule,dict(stats,**info)

    def make_model(self,bank,fields,rule):
        return Model(bank,fields,rule)

    def verify_claim(self,feature,fields,name,*,space):
        require(space==parent.SPACE and feature.shape==(parent.DEPTH,320)
                and fields.shape==SHAPE and np.isfinite(fields).all(),"Expected one aligned descriptor")
        j=self.names.index(name)
        values=[]
        y=cond.witness(fields[None])
        for bank,model in self.stages:
            if j>=len(bank.names):
                continue
            s,_,_,z=bank.gate.full(feature[None])
            plane=bank.table(s,z)[0,j,2]
            K=bank.gate.kernel(feature[None],bank.gate.bank)[0].mean(0)
            signal=model.fit.score(K,y)
            t=(signal[0,j,1]-model.cut[1])/model.scale[1]
            rescue=model.evaluate(signal,z[:,:6].mean(1))[0,0]
            values.append(float(np.maximum(plane+np.tanh(.5*t),np.tanh(.5*rescue))))
        require(np.isfinite(values).all(),"Nonfinite monotone decision")
        score=min(values)
        return dict(candidate=name,margin=score,accepted=score>=0,output=name if score>=0 else None)


def read_ranks(*args):
    return pairs.read_ranks(*args,apply=combine)


def replay(*args):
    return offsets.replay(*args,bank_type=Bank,fit_support=enrollment,ranked=read_ranks)


if __name__=="__main__":
    base.run(*sys.argv[1:],bank_type=Bank,frozen=replay)
