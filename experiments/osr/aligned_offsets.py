"""Leave one transmitter out, then separate probe and claimant baselines on the off-diagonal."""
import os
import sys
from time import perf_counter

import numpy as np

from experiments.pamf_phase2_practical.io import read,write,require
from . import aligned_angular as prev
from .aligned_angular import base,cond,paired,parent,quality,SHAPE
from .sequence_snapshot import prefixes

SPACE=prev.SPACE+"-offsets-v1"
INPUTS=("angular","tangent","conditional","angular_plain","cosine")
TYPES=("offset","full","center","znorm","rotated")
DIRECT=INPUTS+tuple(kind+"_"+key for kind in TYPES for key in INPUTS)
MODES=DIRECT+("mean_other",)+quality.CHECKS
UNIONS=("conditional","tangent","angular","offset_angular","offset_tangent","offset_conditional")
ROUTES=DIRECT+("mean_other",)+tuple(k+"_union" for k in UNIONS[1:])
ARMS=(("plane_margin","locked_plane")+MODES+tuple(k+"_link" for k in ROUTES)
      +tuple("locked_"+k for k in ROUTES))
PRIMARY="locked_offset_angular"
IX=[prev.DIRECT.index(k) for k in INPUTS]
PARAMS=(len(INPUTS),4)


def effects(values):
    """Fit a probe effect and a centered claimant effect to directed pairs of distinct devices."""
    n=len(values)
    require(n>=4 and values.shape==(n,5,n,len(INPUTS)),"Bad impostor sample layout")
    keep=~np.eye(n,dtype=bool)
    x=np.where(keep[:,None,:,None],values,0.)
    require(np.isfinite(x).all(),"Nonfinite off-diagonal scores")
    xbar=x.mean(1)
    row=xbar.sum(1)/(n-1)
    col=xbar.sum(0)/(n-1)
    centered=np.where(keep[:,:,None],xbar-row[:,None],0.)
    precision=n*(n-2)/(n-1)
    beta=centered.sum(0)/precision
    alpha=row+beta/(n-1)
    residual=np.where(keep[:,:,None],xbar-alpha[:,None]-beta,0.)
    err=(residual**2).sum((0,1))/(n*(n-1)-(2*n-1))
    strength=(beta**2).sum(0)/(n-1)
    reliability=np.maximum(0.,1.-err/precision/np.maximum(strength,1.e-12))
    variance=np.where(keep[:,None,:,None],(x-col)**2,0.).sum((0,1))/(5*(n-1))
    # One device-equivalent pooled variance prevents overconfident scales in small cohorts.
    pooled=variance.mean(0)
    gain=np.sqrt((pooled+1.e-10)/(((n-1)*variance+pooled)/n+1.e-10))
    coef=np.stack((beta*reliability,beta,col,gain),axis=-1)
    return coef,dict(reliability=reliability.tolist(),bias_sd=np.sqrt(strength).tolist(),
                     pair_noise=np.sqrt(err).tolist())


def cohort(bank,fields,rule):
    """A held device contributes no observations to its simulated gallery."""
    n=len(fields)
    indices=np.arange(n*5).reshape(n,5)
    gram=bank.gate.gram.mean(0)
    y=cond.witness(fields.reshape(-1,*SHAPE))
    cut,scale=rule[-2*len(prev.DIRECT):].reshape(2,-1)[:,IX]
    values=np.zeros((n,5,n,len(IX)))
    for i in range(n):
        other=np.arange(n)!=i
        tr,te=indices[other].ravel(),indices[i]
        model=prev.Evidence(gram[np.ix_(tr,tr)],y[tr],5)
        data=model.score(gram[np.ix_(te,tr)],y[te])[:,:,IX]
        values[i][:,other]=(data-cut)/scale
    return values


def enrollment(bank,fields,rule):
    values=cohort(bank,fields,rule)
    coeff,stats=effects(values)
    return np.r_[rule,coeff.ravel()],stats


def correct(x,c):
    beta,full,col,gain=np.moveaxis(c,-1,0)
    return np.concatenate((x,x-beta,x-full,x-(col-col.mean(0)),
                           (x-col)*gain+col.mean(0),x-np.roll(beta,1,axis=0)),axis=2)


def combine(history,plane,z,c):
    adjusted=correct(z[:,:,IX],c)
    modes=np.concatenate((adjusted,z[:,:,len(prev.DIRECT):]),axis=2)
    return prev.prev.update(history,plane,modes,modes=MODES,direct_names=DIRECT,unions=UNIONS,
                            routes=ROUTES,arms=ARMS)


class Model(prev.Model):
    modes=MODES

    def __init__(self,bank,fields,rule):
        n=len(bank.names)
        require(rule.shape==(prev.SIZE+n*np.prod(PARAMS),) and np.isfinite(rule).all(),"Wrong offset rule")
        super().__init__(bank,fields,rule[:prev.SIZE])
        self.offsets=rule[prev.SIZE:].reshape(n,*PARAMS)
        self.rule=rule

    def deployed(self,x,z,j):
        return super().deployed(x,z,j)-self.offsets[j,0,0]


class Bank(prev.Bank):
    membership=parent.Membership
    verifier="aligned_offsets"
    space=SPACE
    arms=ARMS
    model_type=Model
    combine=staticmethod(combine)

    def fit_rule(self,bank,fields):
        old,stats=super().fit_rule(bank,fields)
        rule,info=enrollment(bank,fields,old)
        return rule,dict(stats,**info)

    def make_model(self,bank,fields,rule):
        return Model(bank,fields,rule)

    def save(self,path):
        require(self.stages,"Missing registration")
        with path.open("xb") as f:
            np.savez(f,space=self.space,names=self.names,ids=self.ids,support=self.fields,
                     sizes=[len(b.names) for b,_ in self.stages],
                     **{f"rule_{len(b.names)}":m.rule for b,m in self.stages})

    @classmethod
    def load(cls,path,bank_file):
        bank=cls.membership.load(bank_file)
        seq=cls()
        with np.load(path,allow_pickle=False) as f:
            fields=f["support"]
            require(str(f["space"])==cls.space and tuple(f["names"])==bank.names and
                    tuple(f["ids"])==bank.ids and np.array_equal(f["sizes"],bank.gate.counts)
                    and fields.shape==(len(bank.names),5,*SHAPE),"Wrong registered fields")
            for stage in prefixes(bank):
                n=len(stage.names)
                seq._append(stage,fields[:n],f[f"rule_{n}"])
        return seq


def replay(c,root,cap,evidence,dst,extract,probe,*,bank_type=Bank,fit_support=enrollment,ranked=None):
    import torch
    from .predict import take
    src=root.parent/c["field_ref"]/"osr"
    meta=read(src/"complete.json")
    require(meta["module"]==prev.SPACE and not meta["truth_read"] and not meta["query_fit"]
            and meta["model_seed"]==c["seed"] and meta["parent"]==c["parent"]
            and meta["support_and_blind_inputs"]==c["evidence_ref"],"Wrong angular OSR inputs")
    records=[]
    seq=bank_type()
    for n,sid,row in zip(c["stages"],c["splits"],meta["records"],strict=True):
        f=evidence/f"state-{n}.npz"
        tic=perf_counter()
        frozen=prev.Bank.load(src/f.name,f)
        with np.load(cap/(sid+".npz"),allow_pickle=False) as data:
            added,tx,_=take(data,c,sid,len(seq.names),n,seq.ids)
        require(row["split"]==sid and row["classes"]==n and seq.names+tuple(tx)==frozen.names
                and seq.ids+tuple(added)==frozen.ids,"Mismatched support")
        bank,model=frozen.stages[-1]
        start=perf_counter()
        rule,stats=fit_support(bank,frozen.fields,model.rule)
        fit=perf_counter()-start
        seq._append(bank,frozen.fields,rule)
        file=dst/f.name
        seq.save(file)
        seq=bank_type.load(file,f)
        elapsed=perf_counter()-tic
        times=[]
        for _ in range(6):
            start=perf_counter()
            feature,fields=extract(probe,True)
            seq.verify_claim(feature[0],fields[0],seq.names[0],space=parent.SPACE)
            torch.cuda.synchronize()
            times.append((perf_counter()-start)*1000.)
        records.append(dict(classes=n,split=sid,added=len(added),support_feature_s=0.,fit_s=fit,
            load_s=elapsed-fit,state_bytes=f.stat().st_size+file.stat().st_size,
            incremental_state_bytes=file.stat().st_size,b1_median_ms=float(np.median(times[1:])),
            b1_p95_ms=float(np.quantile(times[1:],.95)),quality_scale=row["quality_scale"],**stats))
        print("OFFSETS_FROZEN",n,fit,flush=True)
    history=ids=None
    for row,(bank,model) in zip(records,seq.stages,strict=True):
        n=row["classes"]
        tic=perf_counter()
        file=f"choices-{n}.npz"
        with np.load(src/file,allow_pickle=False) as a:
            if ids is None:
                ids=a["ids"]
                require(len(set(ids))==len(ids)==1728 and not set(ids).intersection(seq.ids),"Invalid records")
            require(str(a["space"])==prev.SPACE and str(a["split"])==row["split"]
                    and tuple(a["names"])==bank.names and np.array_equal(a["ids"],ids)
                    and not {"truth","y"}.intersection(a.files) and tuple(a["arms"])==prev.ARMS,
                    "Wrong blind table")
            table=a["scores"]
        z=table[:,:,[prev.ARMS.index(k) for k in prev.MODES]]
        plane=table[:,:,prev.ARMS.index("plane_margin")]
        extra={}
        if ranked is None:
            history=combine(history,plane,z,model.offsets)
        else:
            history,extra=ranked(history,plane,z,model,evidence/file,ids,row["split"],bank.names)
        with (dst/file).open("xb") as f:
            np.savez(f,ids=ids,names=bank.names,split=row["split"],arms=bank_type.arms,
                     space=bank_type.space,scores=history,**extra)
        row.update(query_count=len(ids),decision_s=perf_counter()-tic)
        print("OFFSETS_CHOICES",n,len(ids),flush=True)
    write(dst/"complete.json",dict(module=bank_type.space,path="osr",records=records,truth_read=False,query_fit=False,
          model_seed=c["seed"],parent=c["parent"],support_and_blind_inputs=c["evidence_ref"],
          field_ref=c["field_ref"],modes=bank_type.model_type.modes,query_features_s=0.,
          gpu=os.environ["CUDA_VISIBLE_DEVICES"],peak_cuda_mib=torch.cuda.max_memory_reserved()/2**20))


if __name__=="__main__":
    base.run(*sys.argv[1:],bank_type=Bank,frozen=replay)
