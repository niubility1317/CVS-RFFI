"""Estimate selection effects by the rank of a frozen six-view support similarity."""
import sys
import numpy as np
from experiments.pamf_phase2_practical.io import require
from . import aligned_offsets as prev,aligned_angular as angular,aligned_random_effects as random
from . import band_span,partial_identity
from .aligned_offsets import SHAPE,base,paired,parent,quality,INPUTS,IX,PARAMS

SPACE=prev.SPACE+"-ranks-v1"
KEYS=INPUTS[:3]
TYPES=("raw","offset","rank","solo","first","reverse","always")
DIRECT=tuple((kind+"_" if kind!="raw" else "")+key for kind in TYPES for key in KEYS)
MODES=DIRECT+("mean_other",)+quality.CHECKS
UNIONS=("conditional","tangent","angular","offset_angular","rank_angular","rank_tangent","solo_angular")
ROUTES=DIRECT+("mean_other",)+tuple(k+"_union" for k in UNIONS[1:])
ARMS=(("plane_margin","locked_plane")+MODES+tuple(k+"_link" for k in ROUTES)
      +tuple("locked_"+k for k in ROUTES))
PRIMARY="locked_rank_angular"


def rank_weights(sim):
    """Uniformly split a tie across its consecutive ranks; rank 0 is strongest."""
    require(sim.ndim==2 and np.isfinite(sim).all(),"Invalid similarities")
    lo=(sim[:,None,:]>sim[:,:,None]).sum(2)
    size=(sim[:,None,:]==sim[:,:,None]).sum(2)
    r=np.arange(sim.shape[1])
    return ((lo[:,:,None]<=r)&(r<(lo+size)[:,:,None]))/size[:,:,None]


def transport(profile):
    """Expected rank effect after uniformly deleting one non-claimant, holding the order fixed."""
    m=len(profile)
    r=np.arange(m+1)
    a=(r/m).reshape((-1,)+(1,)*(profile.ndim-1))
    return a*profile[np.maximum(r-1,0)]+(1.-a)*profile[np.minimum(r,m-1)]


def rank_profile(gram,values,coef):
    n=len(values)
    ix=np.arange(n*5).reshape(n,5)
    total=np.zeros((n-1,2,len(KEYS)))
    for i in range(n):
        other=np.arange(n)!=i
        tr,te=ix[other].ravel(),ix[i]
        models=band_span.fit(gram[:,tr][:,:,tr],5)
        z=partial_identity.responses(models,gram[:,te][:,:,tr],gram[:,te,te])
        probs=rank_weights(z.mean(1))
        x=values[i][:,other,:len(KEYS)]
        offset=x-coef[other,:len(KEYS),0]
        total+=np.einsum("bjr,bjkm->rkm",probs,np.stack((offset,x),axis=2))
    avg=total/(n*5)
    return transport(avg-avg.mean(0))


def enrollment(bank,fields,rule):
    values=prev.cohort(bank,fields,rule)
    coef,stats=prev.effects(values)
    profile=rank_profile(bank.gate.gram,values,coef)
    stats.update(first_effect=profile[0,0].tolist(),last_effect=profile[-1,0].tolist(),
                 mean_effect=profile[:,0].mean(0).tolist())
    return np.r_[rule,coef.ravel(),profile.ravel()],stats


def combine(history,plane,z,model,sim):
    w=rank_weights(sim)
    levels=model.profile
    raw=z[:,:,IX[:len(KEYS)]]
    centered=raw-model.offsets[:,:len(KEYS),0]
    corr=w@levels[:,0]
    first=w[:,:,:1]*levels[0,0]
    mean=levels[0,0]  # Treat every nominee as the top impostor, regardless of its proxy rank.
    scores=(raw,centered,centered-corr,raw-w@levels[:,1],centered-first,
            centered-w@levels[::-1,0],centered-mean)
    modes=np.concatenate((*scores,z[:,:,len(angular.DIRECT):]),axis=2)
    return random.update(history,plane,modes,modes=MODES,direct_names=DIRECT,unions=UNIONS,
                         routes=ROUTES,arms=ARMS)


class Model(prev.Model):
    modes=MODES

    def __init__(self,bank,fields,rule):
        n=len(bank.names)
        length=n*2*len(KEYS)
        require(rule.shape==(angular.SIZE+n*np.prod(PARAMS)+length,) and np.isfinite(rule).all(),
                "Invalid rank profile")
        super().__init__(bank,fields,rule[:-length])
        self.profile=rule[-length:].reshape(n,2,len(KEYS))
        self.rule=rule

    def ranked(self,x,z,j,sim):
        correction=rank_weights(sim)[0,j]@self.profile[:,0,0]
        return super().deployed(x,z,j)-correction


class Bank(prev.Bank):
    verifier="aligned_rank"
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
        for bank,model in self.stages:
            if j>=len(bank.names):
                continue
            s,_,_,z=bank.gate.full(feature[None])
            plane=bank.table(s,z)[0,j,2]
            value=model.ranked(feature,fields,j,z[:,:6].mean(1))
            values.append(float(plane+np.tanh(.5*value)))
        require(np.isfinite(values).all(),"Nonfinite rank decision")
        score=min(values)
        return dict(candidate=name,margin=score,accepted=score>=0,output=name if score>=0 else None)


def read_ranks(history,plane,z,model,path,ids,sid,names):
    with np.load(path,allow_pickle=False) as a:
        require(str(a["space"])==parent.SPACE and str(a["split"])==sid and tuple(a["names"])==names
                and np.array_equal(a["ids"],ids) and not {"y","truth"}.intersection(a.files),
                "Unmatched frozen R127 responses")
        sim=a["predictive"][:,:6].mean(1)
    require(sim.shape==plane.shape,"Wrong six-response table")
    table=combine(history,plane,z,model,sim)
    return table,dict(proxy=sim)


def replay(*args):
    return prev.replay(*args,bank_type=Bank,fit_support=enrollment,ranked=read_ranks)


if __name__=="__main__":
    base.run(*sys.argv[1:],bank_type=Bank,frozen=replay)
