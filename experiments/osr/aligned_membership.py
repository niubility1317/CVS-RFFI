"""Separate membership evidence over all names from verification of one R88 name."""
import sys

import numpy as np
from scipy.special import logsumexp
from experiments.pamf_phase2_practical.io import require
from . import aligned_offsets as offsets,aligned_angular as angular,aligned_rank as prev
from . import aligned_random_effects as random,partial_identity,band_span
from . import aligned_conditional as cond
from .aligned_rank import base,parent,paired,SHAPE,quality,rank_weights,transport

SPACE=prev.SPACE+"-membership-v1"
INDEX=[angular.DIRECT.index(k) for k in ("conditional","tangent")]
POOLS=("pool","conditional_pool","flat","reverse","common","peak","others","named","no_rank")
CONTROLS=("plane_margin","locked_plane","conditional","tangent","mean_other","conditional_link",
          "tangent_link","locked_conditional","locked_tangent","locked_mean_other","locked_tangent_union")
MODES=POOLS+quality.CHECKS
ARMS=CONTROLS+MODES+tuple("locked_"+k for k in POOLS)+tuple("current_"+k for k in POOLS)
PRIMARY="current_pool"


class Scores(random.Evidence):
    """Same two R150 controls, skipping unused covariance fits in the many small folds."""
    def __init__(self,K,y,k):
        self.fit=cond.Regressors(K,y,k)
        self.n=self.fit.n
        means=random.coordinates(y).reshape(self.n,k,40,2,3).mean(1)
        self.axes=base.unit(means.sum(0)-means)

    def score(self,cross,y):
        return np.stack([self.controls(cross,y,j) for j in range(self.n)],axis=1)


def episodes(G,y,*,full=False):
    """Each probe is absent. The true and foreign trials use the identical four-shot gallery."""
    n=len(y)//5
    ix=np.arange(5*n).reshape(n,5)
    for absent in range(n):
        keep=np.arange(n)!=absent
        j=np.arange(n-1)
        for f in range(5):
            tr=np.delete(ix[keep],f,axis=1).ravel()
            te=ix[:,f]
            gram=G[:,tr][:,:,tr]
            cross=G[:,te][:,:,tr]
            z=partial_identity.responses(band_span.fit(gram,4),cross,G[:,te,te])
            model=Scores(gram.mean(0),y[tr],4)
            s=model.score(cross.mean(0),y[te])
            w=rank_weights(z.mean(1))
            trial=s[keep,j],w[keep,j],s[absent],w[absent]
            if full:
                yield trial,absent,f,s,z,gram,cross,G[:,te,te]
            else:
                yield trial


def calibrate(pos,rank,neg,other):
    m=neg.shape[1]
    n=m+1
    # Each positive reappears in m episodes. One pooled pseudo-count over all ranks.
    observed=rank.sum(0)/m
    probability=(observed+1./m)/(observed.sum()+1.)
    weights=transport(probability)
    weights/=weights.sum()
    null=np.einsum("bjr,bjc->rc",other,neg)/len(neg)
    def estimate(center):
        a=pos-rank@center
        b=neg-other@center
        shift=a.mean(0)
        variance=.5*(a.var(0)+b.var((0,1)))+1.e-10
        return np.stack((shift,shift/variance))
    common=np.broadcast_to(null.mean(0),null.shape)
    fit,control=estimate(null),estimate(common)
    stats=dict(true_top=float(rank[:,0].mean()),rank_mass=weights.tolist(),null_top=null[0].tolist(),
               shifts=fit[0].tolist(),slopes=fit[1].tolist(),true_trials=len(pos),foreign_trials=len(neg))
    require(np.isclose(weights.sum(),1.) and (weights>0).all() and len(weights)==n,"Bad rank weights")
    return np.r_[weights,transport(null).ravel(),fit.ravel(),control.ravel()],stats


def enrollment(bank,fields,rule):
    y=cond.witness(fields.reshape(-1,*SHAPE))
    groups=zip(*episodes(bank.gate.gram,y),strict=True)
    params,stats=calibrate(*(np.stack(col).reshape(-1,*col[0].shape[1:]) if i<2 else np.stack(col)
                             for i,col in enumerate(groups)))
    return np.r_[rule,params],stats


def marginal(logits,weights):
    return logsumexp(logits+np.log(weights),axis=1)


def membership(s,sim,rule):
    """Log mean of name-specific likelihood ratios, conditioning on the observed ordering."""
    n=s.shape[1]
    w=rule[:n]
    center=rule[n:3*n].reshape(n,2)
    delta,slope,raw_delta,raw_slope=rule[-8:].reshape(4,2)
    r=rank_weights(sim)
    weights=r@w
    corrected=(s-r@center-.5*delta)*slope
    original=(s-center.mean(0)-.5*raw_delta)*raw_slope
    t=corrected[:,:,1]
    joint=t+np.log(weights)
    mask=~np.eye(n,dtype=bool)
    # Remove exactly the nominated name, and renormalize the remaining prior.
    others=logsumexp(joint[:,np.broadcast_to(np.arange(n),(n,n))[mask].reshape(n,n-1)],axis=2)-np.log1p(-weights)
    def repeat(v):
        return np.broadcast_to(v[:,None],t.shape)
    return np.stack((repeat(logsumexp(joint,axis=1)),repeat(marginal(corrected[:,:,0],weights)),
                     repeat(logsumexp(t,axis=1)-np.log(n)),repeat(marginal(t,r@w[::-1])),
                     repeat(marginal(original[:,:,1],weights)),repeat(joint.max(1)),
                     others,joint+np.log(n),repeat(logsumexp(original[:,:,1],axis=1)-np.log(n))),axis=-1)


def combine(history,plane,z,model,sim,*,more=None,pool_names=POOLS,arms=ARMS):
    q=z[:,:,INDEX]
    s=q*model.scale+model.cut
    pools=membership(s,sim,model.extra)
    if more is not None:
        pools=np.concatenate((pools,more),axis=2)
    links=plane[:,:,None]+np.tanh(.5*q)
    other=z[:,:,len(angular.DIRECT)]
    backup=np.maximum(links,np.tanh(.5*other[:,:,None]))
    locked=np.concatenate((plane[:,:,None],links,backup),axis=-1)
    rescue=np.tanh(.5*pools)
    step=np.maximum(links[:,:,1:2],rescue)
    if history is not None:
        n=history.shape[1]
        require(history.shape==(len(z),n,len(arms)) and n<plane.shape[1],"Wrong prefix")
        cols=[arms.index(k) for k in ("locked_plane","locked_conditional","locked_tangent",
                                     "locked_mean_other","locked_tangent_union")]
        old=[arms.index("locked_"+name) for name in pool_names]
        locked[:,:n]=np.minimum(locked[:,:n],history[:,:,cols])
        step[:,:n]=np.minimum(step[:,:n],history[:,:,old])
    current=np.maximum(locked[:,:,2:3],rescue)
    out=np.concatenate((plane[:,:,None],locked[:,:,:1],q,other[:,:,None],links,locked[:,:,1:],
                        pools,z[:,:,-6:],step,current),axis=2)
    require(out.shape==(*plane.shape,len(arms)) and np.isfinite(out).all(),"Invalid member scores")
    return out


class Model:
    modes=MODES
    def __init__(self,bank,fields,rule):
        n=len(bank.names)
        require(rule.shape==(angular.SIZE+3*n+8,) and np.isfinite(rule).all(),"Invalid member rule")
        self.rule=rule
        self.extra=rule[angular.SIZE:]
        self.cut,self.scale=rule[angular.SIZE-2*len(angular.DIRECT):angular.SIZE].reshape(2,-1)[:,INDEX]
        require((self.scale>0).all() and (self.extra[:n]>0).all()
                and np.isclose(self.extra[:n].sum(),1.),"Invalid weights")
        self.fit=Scores(bank.gate.gram.mean(0),cond.witness(fields.reshape(-1,*SHAPE)),5)


class Bank(offsets.Bank):
    verifier="aligned_membership"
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
            t=model.fit.controls(K,y,j)[0,1]
            values.append(float(plane+np.tanh(.5*(t-model.cut[1])/model.scale[1])))
        membership_score=membership(model.fit.score(K,y),z[:,:6].mean(1),model.extra)[0,j,0]
        score=float(max(min(values),np.tanh(.5*membership_score)))
        require(np.isfinite(values).all() and np.isfinite(membership_score),"Nonfinite membership decision")
        return dict(candidate=name,margin=score,accepted=score>=0,output=name if score>=0 else None)


def read_ranks(history,plane,z,model,path,ids,sid,names):
    with np.load(path,allow_pickle=False) as a:
        require(str(a["space"])==parent.SPACE and str(a["split"])==sid and tuple(a["names"])==names
                and np.array_equal(a["ids"],ids) and not {"y","truth"}.intersection(a.files),
                "Unmatched frozen R127 responses")
        sim=a["predictive"][:,:6].mean(1)
    require(sim.shape==plane.shape,"Wrong six-response table")
    return combine(history,plane,z,model,sim),dict(proxy=sim)


def replay(*args):
    return offsets.replay(*args,bank_type=Bank,fit_support=enrollment,ranked=read_ranks)


if __name__=="__main__":
    base.run(*sys.argv[1:],bank_type=Bank,frozen=replay)
