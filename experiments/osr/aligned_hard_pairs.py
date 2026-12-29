"""Paired enrollment swaps for evidence on the difficult side of a support-only gate."""
import sys

import numpy as np
from scipy.special import expit,logsumexp

from experiments.pamf_phase2_practical.io import require
from . import aligned_membership as prev
from .aligned_membership import offsets,angular,base,cond,parent,paired,SHAPE,quality,INDEX,rank_weights
from .named_plane import Constraints
from .named_hull import observations

SPACE=prev.SPACE+"-hard-pairs-v1"
LEARNED=("tail","uniform","independent","easy","known_tail","foreign_tail","hit_tail",
         "miss_tail","average","shape","guard")
POOLS=prev.POOLS+LEARNED
MODES=POOLS+quality.CHECKS
ARMS=prev.CONTROLS+MODES+tuple("locked_"+k for k in POOLS)+tuple("current_"+k for k in POOLS)
PRIMARY="locked_tail"
D=4
SIZE=len(LEARNED)*(D+1)


def coordinates(q,sim):
    """All components are symmetric in the gallery and depend on a single packet."""
    t=q[:,:,1]
    avg=t.mean(1)
    peak=rank_weights(sim)[:,:,0]
    return np.column_stack((avg,logsumexp(t,axis=1)-np.log(t.shape[1])-avg,
                            (peak*t).sum(1)-avg,(q[:,:,0]-t).mean(1)))


def proxy(z,q,w):
    # R127 assigned its simulated nominee by the second partial response.
    x,y=observations(z)
    design=np.concatenate((x,y[:,:,1]),axis=2)
    margins=.5*(design@w[:-2]+w[-2])+np.tanh(.5*q[:,:,1])
    return margins[np.arange(len(z)),z[:,1].argmax(1)]


def pair_design(features,margin,agreement):
    """For probe (h,f), use its own held-out gallery as the foreign counterfactual."""
    n=len(features)
    a,b=np.where(~np.eye(n,dtype=bool))
    def pair(x):
        return x[a,:,b].reshape(-1,*x.shape[3:]),x[b,:,b].reshape(-1,*x.shape[3:])
    known,foreign=pair(features)
    good,bad=pair(margin)
    votes=pair(agreement)[0]
    return known,foreign,good,bad,votes


def fisher(a,b,weights,n,*,paired_cov=True,columns=None):
    """Shrink the covariance of paired differences toward the pooled within-role diagonal."""
    w=weights/weights.sum()
    pa,pb=w@a,w@b
    x,y=a-pa,b-pb
    pooled=.5*((x.T*w)@x+(y.T*w)@y)
    scatter=((x-y).T*w)@(x-y) if paired_cov else pooled
    diag=np.maximum(pooled.diagonal(),1.e-10)
    shrunk=(n*scatter+D*np.diag(diag))/(n+D)
    use=np.arange(D) if columns is None else np.asarray(columns)
    slope=np.zeros(D)
    delta=pa-pb
    slope[use]=np.linalg.solve(shrunk[np.ix_(use,use)],delta[use])
    slope*=float(slope@delta)/max(float(slope@pooled@slope),1.e-10)
    return np.r_[slope,-.5*(pa+pb)@slope]


def fit_pairs(a,b,good,bad,votes,n):
    require(a.shape==b.shape==(5*n*(n-1),D) and np.isfinite(a).all() and np.isfinite(b).all(),
            "Incomplete device exchanges")
    pos,neg=expit(-good),expit(-bad)
    hard=pos*neg
    easy=expit(good)*expit(bad)
    weights=(hard,np.ones(len(a)),hard,easy,pos,neg,hard*votes,hard*(1.-votes),hard,hard)
    cols={"average":[0],"shape":[1,2,3]}
    coeff=[fisher(a,b,w,n,paired_cov=key!="independent",columns=cols.get(key))
           for key,w in zip(LEARNED[:-1],weights,strict=True)]
    # Each distinct foreign record occurs once per possible exchange.
    guard=coeff[0].copy()
    score=b@guard[:-1]+guard[-1]
    ix=np.argsort(score)
    cdf=hard[ix].cumsum()/hard.sum()
    guard[-1]-=max(0.,float(score[ix[min(np.searchsorted(cdf,.9),len(ix)-1)]]))
    rules=np.stack((*coeff,guard))
    require(np.isfinite(rules).all(),"Nonfinite rescue rule")
    scores=lambda x:x@rules[:,:D].T+rules[:,D]
    hit,alien=scores(a),scores(b)
    w=hard/hard.sum()
    return rules,dict(known_proxy_reject=float((good<0).mean()),unknown_proxy_reject=float((bad<0).mean()),
                      joint_proxy_reject=float(((good<0)&(bad<0)).mean()),matched_pairs=len(a),
                      votes=float(votes.mean()),tail_votes=float(w@votes),tail_rule=rules[0].tolist(),
                      weighted_win=(w@((hit>alien)+.5*(hit==alien))).tolist(),
                      weighted_hit=(w@(hit>=0)).tolist(),weighted_unknown=(w@(alien>=0)).tolist())


def enrollment(bank,fields,rule):
    n=len(bank.names)
    cut,scale=rule[-2*len(angular.DIRECT):].reshape(2,-1)[:,INDEX]
    w=bank.gate.params[f"plane_margin_{n}"]
    features=np.empty((n,5,n,D))
    gates=np.empty((n,5,n))
    votes=np.zeros_like(gates)
    y=cond.witness(fields.reshape(-1,*SHAPE))
    trials=[]
    for trial,i,f,s,z,G,cross,diag in prev.episodes(bank.gate.gram,y,full=True):
        trials.append(trial)
        q=(s-cut)/scale
        features[i,f]=coordinates(q,z.mean(1))
        extra=Constraints(G,4).scores(cross,diag)
        gates[i,f]=proxy(np.concatenate((z,extra),axis=1),q,w)
        keep=np.arange(n)!=i
        chosen=z[keep].argmax(2)==np.arange(n-1)[:,None]
        votes[i,f,keep]=(chosen.sum(1)+1./(n-1))/7.
    groups=zip(*trials,strict=True)
    old,stats=prev.calibrate(*(np.stack(col).reshape(-1,*col[0].shape[1:]) if i<2 else np.stack(col)
                               for i,col in enumerate(groups)))
    learned,info=fit_pairs(*pair_design(features,gates,votes),n)
    return np.r_[rule,old,learned.ravel()],dict(stats,**info)


def combine(history,plane,z,model,sim):
    features=coordinates(z[:,:,INDEX],sim)
    scores=features@model.learned[:,:D].T+model.learned[:,D]
    more=np.broadcast_to(scores[:,None],(*plane.shape,len(LEARNED)))
    return prev.combine(history,plane,z,model,sim,more=more,pool_names=POOLS,arms=ARMS)


class Model(prev.Model):
    modes=MODES
    def __init__(self,bank,fields,rule):
        super().__init__(bank,fields,rule[:-SIZE])
        self.fit_gate=bank.gate
        self.learned=rule[-SIZE:].reshape(len(LEARNED),D+1)
        require(np.isfinite(self.learned).all(),"Invalid hard-pair coefficients")
        self.rule=rule


class Bank(prev.Bank):
    verifier="aligned_hard_pairs"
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
            q=(model.fit.score(K,y)-model.cut)/model.scale
            x=coordinates(q,z[:,:6].mean(1))[0]
            rescue=x@model.learned[0,:D]+model.learned[0,D]
            values.append(float(np.maximum(plane+np.tanh(.5*q[0,j,1]),np.tanh(.5*rescue))))
        require(np.isfinite(values).all(),"Nonfinite pair decision")
        score=min(values)
        return dict(candidate=name,margin=score,accepted=score>=0,output=name if score>=0 else None)


def read_ranks(history,plane,z,model,path,ids,sid,names,*,apply=combine):
    with np.load(path,allow_pickle=False) as a:
        require(str(a["space"])==parent.SPACE and str(a["split"])==sid and tuple(a["names"])==names
                and np.array_equal(a["ids"],ids) and not {"y","truth"}.intersection(a.files),
                "Unmatched frozen R127 responses")
        raw=a["predictive"]
    require(raw.shape==(len(ids),8,len(names)),"Wrong partial responses")
    sim=raw[:,:6].mean(1)
    w=model.fit_gate.params[f"plane_margin_{len(names)}"]
    margin=proxy(raw,z[:,:,INDEX],w)
    return apply(history,plane,z,model,sim),dict(proxy=sim,proxy_margin=margin,proxy_name=raw[:,1].argmax(1))


def replay(*args):
    return offsets.replay(*args,bank_type=Bank,fit_support=enrollment,ranked=read_ranks)


if __name__=="__main__":
    base.run(*sys.argv[1:],bank_type=Bank,frozen=replay)
