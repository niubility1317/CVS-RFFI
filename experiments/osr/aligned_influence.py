"""Separate the influence of the strongest similarity from changing the spectral channel."""
import sys
import numpy as np
from scipy.special import logsumexp

from experiments.pamf_phase2_practical.io import read,require
from . import aligned_membership as prev
from .aligned_membership import offsets,angular,parent,base,paired,cond,SHAPE,quality,INDEX,rank_weights

SPACE=prev.SPACE+"-influence-v1"
DELETIONS=("all_views","nonleading","clipped","boost","drop_second","drop_last",
           "jackknife","worst","drop_claim","intersect","separate","all_conditional",
           "drop_conditional","drop_tangent","all_common","drop_common","vote_delete")
POOLS=prev.POOLS+DELETIONS
MODES=POOLS+quality.CHECKS
ARMS=prev.CONTROLS+MODES+tuple("locked_"+k for k in POOLS)+tuple("current_"+k for k in POOLS)
PRIMARY="locked_clipped"


def leave_one(evidence,lead):
    """Compute on the log scale even when one nearly unit posterior mass is removed."""
    n=evidence.shape[1]
    require(evidence.ndim==3 and evidence.shape[-1]==2 and n>1
            and lead.shape==evidence.shape[:2] and np.allclose(lead.sum(1),1.)
            and (lead>=0.).all() and (lead<=1.).all(),"Invalid excluded mass")
    return logsumexp(evidence,axis=1,b=(1.-lead)[:,:,None])-np.log(n-1.)


def scores(s,response,params):
    n=s.shape[1]
    require(response.shape==(len(s),6,n),"Expected six response fields")
    ranks=rank_weights(response.mean(1))
    center=params[n:3*n].reshape(n,2)
    delta,slope,raw_delta,raw_slope=params[-8:].reshape(4,2)
    e=(s-ranks@center-.5*delta)*slope
    raw=(s-center.mean(0)-.5*raw_delta)*raw_slope
    full=logsumexp(e,axis=1)-np.log(n)
    rest=leave_one(e,ranks[:,:,0])
    a,b=full.mean(1),rest.mean(1)
    keep=~np.eye(n,dtype=bool)
    each=logsumexp(e[:,np.broadcast_to(np.arange(n),(n,n))[keep].reshape(n,n-1)],
                   axis=2)-np.log(n-1.)
    own=each.mean(2)
    top=response==response.max(2,keepdims=True)
    votes=(top/top.sum(2,keepdims=True)).mean(1)
    def repeat(v):
        return np.broadcast_to(v[:,None],own.shape)
    common=(logsumexp(raw,axis=1)-np.log(n)).mean(1)
    extra=(repeat(a),repeat(b),repeat(np.minimum(a,b)),repeat(np.maximum(a,b)),
           repeat(leave_one(e,ranks[:,:,1]).mean(1)),repeat(leave_one(e,ranks[:,:,-1]).mean(1)),
           repeat(own.mean(1)),repeat(own.min(1)),own,np.minimum(own,b[:,None]),
           repeat(np.minimum(full,rest).mean(1)),repeat(full[:,0]),repeat(rest[:,0]),
           repeat(rest[:,1]),repeat(common),repeat(leave_one(raw,ranks[:,:,0]).mean(1)),
           repeat(leave_one(e,votes).mean(1)))
    return np.stack(extra,axis=2)


def combine(history,plane,z,model,response):
    s=z[:,:,INDEX]*model.scale+model.cut
    more=scores(s,response,model.extra)
    return prev.combine(history,plane,z,model,response.mean(1),more=more,pool_names=POOLS,arms=ARMS)


class Model(prev.Model):
    modes=MODES


class Bank(prev.Bank):
    verifier="aligned_influence"
    space=SPACE
    arms=ARMS
    model_type=Model
    combine=staticmethod(combine)

    def make_model(self,bank,fields,rule):
        return Model(bank,fields,rule)

    def verify_claim(self,feature,fields,name,*,space,arm=PRIMARY):
        require(space==parent.SPACE and feature.shape==(parent.DEPTH,320)
                and fields.shape==SHAPE and np.isfinite(fields).all(),"Expected one aligned descriptor")
        require(arm.startswith("locked_") and arm[7:] in DELETIONS,"Expected a locked deletion rule")
        j=self.names.index(name)
        values=[]
        y=cond.witness(fields[None])
        for bank,model in self.stages:
            if j>=len(bank.names):
                continue
            s,_,_,z=bank.gate.full(feature[None])
            plane=bank.table(s,z)[0,j,2]
            cross=bank.gate.kernel(feature[None],bank.gate.bank)[0].mean(0)
            signal=model.fit.score(cross,y)
            t=(signal[0,j,1]-model.cut[1])/model.scale[1]
            rescue=scores(signal,z[:,:6],model.extra)[0,j,DELETIONS.index(arm[7:])]
            values.append(float(np.maximum(plane+np.tanh(.5*t),np.tanh(.5*rescue))))
        require(np.isfinite(values).all(),"Invalid deletion score")
        score=min(values)
        return dict(candidate=name,margin=score,accepted=score>=0,output=name if score>=0 else None)


def read_ranks(history,plane,z,model,path,ids,sid,names):
    with np.load(path,allow_pickle=False) as a:
        require(str(a["space"])==parent.SPACE and str(a["split"])==sid and tuple(a["names"])==names
                and np.array_equal(a["ids"],ids) and not {"y","truth"}.intersection(a.files),
                "Unmatched frozen R127 responses")
        response=a["predictive"][:,:6]
    return combine(history,plane,z,model,response),dict(proxy=response.mean(1))


def replay(c,root,*args):
    src=root.parent/c["member_ref"]/"osr"
    meta=read(src/"complete.json")
    require(meta["module"]==prev.SPACE and not meta["truth_read"] and not meta["query_fit"]
            and meta["field_ref"]==c["field_ref"] and meta["support_and_blind_inputs"]==c["evidence_ref"]
            and meta["parent"]==c["parent"] and meta["model_seed"]==c["seed"]
            and [a["split"] for a in meta["records"]]==c["splits"],"Wrong R153 inputs")
    def reuse(bank,fields,rule):
        n=len(bank.names)
        with np.load(src/f"state-{n}.npz",allow_pickle=False) as state:
            require(str(state["space"])==prev.SPACE and tuple(state["ids"])==bank.ids
                    and tuple(state["names"])==bank.names and np.array_equal(state["sizes"],bank.gate.counts),
                    "Unmatched R153 support")
            params=state[f"rule_{n}"]
        require(np.array_equal(params[:angular.SIZE],rule),"Wrong R150 standardization")
        record=meta["records"][c["stages"].index(n)]
        return params,dict(reused=c["member_ref"],true_top=record["true_top"],rank_mass=record["rank_mass"])
    return offsets.replay(c,root,*args,bank_type=Bank,fit_support=reuse,ranked=read_ranks)


if __name__=="__main__":
    base.run(*sys.argv[1:],bank_type=Bank,frozen=replay)
