"""Exact score changes at fixed identity and one-sided updates from enrolled prefixes."""
import os
import sys
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from experiments.pamf_phase2_practical.io import read,write,require
from . import aligned_axis_update as prev
from .aligned_axis_update import SHAPE,paired,parent,base,quality
from .named_hull import observations

SPACE=prev.SPACE+"-components-v1"
PARTS=("base","own","rival","weight","bias","regression","axis","spectral_cal")
CAL=(0,3,4,7)
CONTROL=("plane_margin","locked_plane","contrast","conditional","locked_conditional","tangent",
         "tangent_link","locked_tangent","mean_other","locked_mean_other","locked_tangent_union",
         "prior_shared","prior_shared_link","axis_update")+quality.CHECKS
POLICIES=("smoothed","smooth_base","smooth_linear","smooth_cut","smooth_all","fixed_cal","birth_score",
          *("fixed_"+k for k in PARTS),"smoothed_union")
ARMS=CONTROL+POLICIES+tuple("locked_"+k for k in POLICIES)
PRIMARY="locked_smoothed"


@dataclass
class Packet:
    base: np.ndarray
    v: np.ndarray
    w: np.ndarray
    r: np.ndarray
    old_axis: np.ndarray
    cut: float
    scale: float

    def term(self,r):
        return np.tanh(.5*(r-self.cut)/self.scale)

    def local(self):
        return self.base+.5*(self.v@self.w[:-2]+self.w[-2])+self.term(self.r)


def packet(bank,model,s,z,tangent,prior,j=None):
    x,y=observations(z)
    v=np.concatenate((x,y[:,:,1]),axis=2)
    if j is not None:
        v=v[:,j:j+1]
    w=bank.gate.params[f"plane_margin_{len(bank.names)}"]
    k=prev.DIRECT.index("tangent")
    c,d=model.cut[k],model.scale[k]
    require(tangent.shape==prior.shape==v.shape[:2] and d>0,"Invalid claim fields")
    return Packet(s[:,4:5],v,w,tangent*d+c,prior*d+c,c,d)


def changes(a,b):
    """Two endpoint averages split bilinear interactions and changes in calibration."""
    h=a.r.shape[1]
    v=b.v[:,:h]
    r=b.r[:,:h]
    p=b.old_axis[:,:h]
    dv=.25*(v-a.v)*(a.w[:-2]+b.w[:-2])
    dw=.25*((v+a.v)@(b.w[:-2]-a.w[:-2]))
    own=dv[:,:,:6].sum(2)+dv[:,:,12]
    rival=dv[:,:,6:12].sum(2)+dv[:,:,13]
    reg=.5*(a.term(p)-a.term(a.r)+b.term(p)-b.term(a.r))
    axis=.5*(a.term(r)-a.term(p)+b.term(r)-b.term(p))
    cal=.5*(b.term(r)-a.term(r)+b.term(a.r)-a.term(a.r))
    return np.stack((np.broadcast_to(b.base-a.base,r.shape),own,rival,dw,
                     np.full_like(r,.5*(b.w[-2]-a.w[-2])),reg,axis,cal),axis=-1)


def smooth(previous,current,delta,gain):
    # Apply changes outside this block immediately, then pool old and new calibrations.
    return current+(1.-gain)*(previous-delta)


def update(history,previous,current,controls):
    local=current.local()
    require(controls.shape==(*local.shape,len(CONTROL)) and
            np.allclose(local,controls[:,:,CONTROL.index("tangent_link")],atol=1.e-6,rtol=1.e-6),
            "Wrong reconstruction of frozen scores")
    out=np.repeat(local[:,:,None],len(POLICIES),axis=2)
    shifts=np.empty((len(out),0,len(PARTS)))
    if previous is not None:
        h=previous.r.shape[1]
        require(history.shape==(len(out),h,len(ARMS)) and h<local.shape[1],"Wrong prefix")
        shifts=changes(previous,current)
        diff=local[:,:h]-previous.local()
        require(np.allclose(shifts.sum(2),diff,atol=1.e-8),"Inexact score change")
        offset=history[:,:,len(CONTROL):len(CONTROL)+len(POLICIES)]-previous.local()[:,:,None]
        gain=1.-h/local.shape[1]
        cal=shifts[:,:,CAL].sum(2)
        blocks=np.stack((cal,shifts[:,:,0],shifts[:,:,3]+shifts[:,:,4],shifts[:,:,7],diff),axis=2)
        out[:,:h,:5]=smooth(offset[:,:,:5],local[:,:h,None],blocks,gain)
        frozen=np.concatenate((cal[:,:,None],diff[:,:,None],shifts),axis=2)
        out[:,:h,5:-1]=local[:,:h,None]+offset[:,:,5:-1]-frozen
        out[:,:h,POLICIES.index("birth_score")]=history[:,:,ARMS.index("birth_score")]
    out[:,:,-1]=np.maximum(out[:,:,0],np.tanh(.5*controls[:,:,CONTROL.index("mean_other")]))
    locked=out.copy()
    if previous is not None:
        locked[:,:h]=np.minimum(locked[:,:h],history[:,:,-len(POLICIES):])
    table=np.concatenate((controls,out,locked),axis=2)
    require(np.isfinite(table).all(),"Nonfinite decision")
    return table,shifts


class Bank(prev.Bank):
    verifier="aligned_components"
    space=SPACE
    arms=ARMS

    def verify_claim(self,feature,fields,name,*,space):
        require(space==parent.SPACE and feature.shape==(parent.DEPTH,320)
                and fields.shape==SHAPE and np.isfinite(fields).all(),"Expected one aligned descriptor")
        j=self.names.index(name)
        previous=None
        for bank,model in self.stages:
            n=len(bank.names)
            if j>=n:
                continue
            s,_,_,z=bank.gate.full(feature[None])
            t,p=model.deployed(feature,fields,j)
            current=packet(bank,model,s,z,np.array([[t]]),np.array([[p]]),j)
            local=current.local().item()
            if previous is None:
                score=value=local
            else:
                cal=changes(previous,current)[0,0,list(CAL)].sum()
                value=smooth(value-previous.local().item(),local,cal,1.-h/n)
                score=min(score,value)
            previous,h=current,n
        require(np.isfinite(score),"Nonfinite decision")
        return dict(candidate=name,margin=float(score),accepted=bool(score>=0),output=name if score>=0 else None)


def replay(c,root,cap,evidence,dst,extract,probe):
    import torch
    from .predict import take
    src=root.parent/c["component_ref"]/"osr"
    meta=read(src/"complete.json")
    require(meta["module"]==prev.SPACE and not meta["truth_read"] and not meta["query_fit"]
            and meta["model_seed"]==c["seed"] and meta["parent"]==c["parent"]
            and meta["support_and_blind_inputs"]==c["evidence_ref"],"Wrong frozen OSR inputs")
    records=[]
    seq=Bank()
    for n,sid,row in zip(c["stages"],c["splits"],meta["records"],strict=True):
        f=evidence/f"state-{n}.npz"
        tic=perf_counter()
        frozen=prev.Bank.load(src/f.name,f)
        with np.load(cap/(sid+".npz"),allow_pickle=False) as data:
            added,tx,_=take(data,c,sid,len(seq.names),n,seq.ids)
        require(row["split"]==sid and row["classes"]==n and seq.names+tuple(tx)==frozen.names
                and seq.ids+tuple(added)==frozen.ids,"Mismatched support")
        bank,model=frozen.stages[-1]
        seq._append(bank,frozen.fields,model.rule)
        file=dst/f.name
        seq.save(file)
        seq=Bank.load(file,f)
        elapsed=perf_counter()-tic
        times=[]
        for _ in range(6):
            start=perf_counter()
            feature,fields=extract(probe,True)
            seq.verify_claim(feature[0],fields[0],seq.names[0],space=parent.SPACE)
            torch.cuda.synchronize()
            times.append((perf_counter()-start)*1000.)
        records.append(dict(classes=n,split=sid,added=len(added),support_feature_s=0.,fit_s=0.,
            load_s=elapsed,state_bytes=f.stat().st_size+file.stat().st_size,
            incremental_state_bytes=file.stat().st_size,b1_median_ms=float(np.median(times[1:])),
            b1_p95_ms=float(np.quantile(times[1:],.95)),quality_scale=row["quality_scale"]))
        print("COMPONENTS_FROZEN",n,elapsed,flush=True)
    history=previous=ids=None
    for row,(bank,model) in zip(records,seq.stages,strict=True):
        n=row["classes"]
        tic=perf_counter()
        file=f"choices-{n}.npz"
        with np.load(evidence/file,allow_pickle=False) as a,np.load(src/file,allow_pickle=False) as b:
            if ids is None:
                ids=a["ids"]
                require(len(set(ids))==len(ids)==1728 and not set(ids).intersection(seq.ids),"Invalid records")
            for data,space in ((a,parent.SPACE),(b,prev.SPACE)):
                require(str(data["space"])==space and str(data["split"])==row["split"]
                        and tuple(data["names"])==bank.names and np.array_equal(data["ids"],ids)
                        and not {"truth","y"}.intersection(data.files),"Wrong blind tables")
            require(tuple(b["arms"])==prev.ARMS,"Wrong inputs")
            controls=b["scores"][:,:,[prev.ARMS.index(k) for k in CONTROL]]
            t,p=(controls[:,:,CONTROL.index(k)] for k in ("tangent","prior_shared"))
            current=packet(bank,model,a["score"],a["predictive"],t,p)
        history,delta=update(history,previous,current,controls)
        with (dst/file).open("xb") as f:
            np.savez(f,ids=ids,names=bank.names,split=row["split"],arms=ARMS,space=SPACE,
                     scores=history,shifts=delta,parts=PARTS)
        previous=current
        row.update(query_count=len(ids),decision_s=perf_counter()-tic)
        print("COMPONENTS_CHOICES",n,len(ids),flush=True)
    write(dst/"complete.json",dict(module=SPACE,path="osr",records=records,truth_read=False,query_fit=False,
          model_seed=c["seed"],parent=c["parent"],support_and_blind_inputs=c["evidence_ref"],
          component_ref=c["component_ref"],modes=POLICIES,query_features_s=0.,
          gpu=os.environ["CUDA_VISIBLE_DEVICES"],peak_cuda_mib=torch.cuda.max_memory_reserved()/2**20))


if __name__=="__main__":
    base.run(*sys.argv[1:],bank_type=Bank,frozen=replay)
