"""Test a newly proposed device against its pattern of similarities to incumbent devices."""
import os
import sys
from time import perf_counter

import numpy as np
from experiments.pamf_phase2_practical.io import read,write,require
from . import aligned_pagr as pagr, partial_identity, band_span
from .aligned_pagr import INPUT

SPACE=pagr.SPACE+"-anchors-v1"
REFERENCE=("plane_margin","tangent_link","clipped","locked_plane","locked_tangent",
           "locked_clipped","locked_joint","locked_profile")
MODES=("incumbent","all_rivals","retained","shifted","uncentered","cross_view",
       "contrast","direct","first_six","strength")
POLICIES=("birth","always","old")
RULES=tuple(action+"_"+key for action in POLICIES for key in MODES)
ARMS=REFERENCE+MODES+RULES
PRIMARY="birth_incumbent"


def precision(models):
    p=np.stack([m.solve for m in models])
    d=np.sqrt(p.diagonal(axis1=1,axis2=2))
    return p/d[:,:,None]/d[:,None,:]


def deleted(response,pi):
    """Delete the candidate column in the ridge system, leaving preprocessing fixed."""
    require(response.ndim==3 and pi.shape==(response.shape[1],response.shape[2],response.shape[2])
            and np.isfinite(response).all() and (abs(response)<1).all(),"Invalid partial correlations")
    u=response/np.sqrt(1.-response**2)
    v=u[:,:,:,None]
    diff=u[:,:,None,:]-v*pi
    other=(1.-pi*pi).clip(min=0.)
    den=np.sqrt(diff**2+(1.+v*v)*other)
    r=np.divide(diff,den,out=np.zeros_like(diff),where=den>0.)
    return r*(1.-np.eye(pi.shape[-1]))


def indices(n,old):
    h=min(n,old or n)
    ix=np.arange(h)
    # A zero-weight dummy element lets old and newly added names share one mask.
    return ix[None]!=np.arange(n)[:,None]


def angles(x,p,mask,*,center=True):
    """Cosine similarity of two anchor profiles by path, excluding the candidate."""
    width=mask.shape[1]
    def trim(a):
        a=a[...,:width]*mask
        if center:
            a=a-mask*(a.sum(-1,keepdims=True)/mask.sum(-1,keepdims=True))
        return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1.e-12)
    return (trim(x)*trim(p)).sum(-1)


def scores(response,pi,old):
    n=response.shape[-1]
    require(response.shape[1]==6 and n>=4 and (old==0 or 3<=old<n),"Wrong cohort")
    x=deleted(response,pi)
    profile=-pi
    mask=indices(n,old)
    centered=angles(x,profile,mask)
    main=centered.mean(1)
    retained=np.broadcast_to(response[:,:,None],x.shape)
    # Rotate only the eligible anchors; never bring the diagonal back into the comparison.
    shifted=np.zeros_like(pi)
    for j in range(n):
        cols=np.flatnonzero(mask[j])
        shifted[:,j,cols]=profile[:,j,np.roll(cols,1)]
    return np.stack((main,angles(x,profile,indices(n,0)).mean(1),
                     angles(retained,profile,mask).mean(1),angles(x,shifted,mask).mean(1),
                     angles(x,profile,mask,center=False).mean(1),
                     angles(x,np.roll(profile,1,axis=0),mask).mean(1),
                     main-(main.sum(1,keepdims=True)-main)/(n-1),response.mean(1),
                     angles(x,profile,indices(n,min(6,n))).mean(1),
                     (centered*abs(centered)).mean(1)),axis=-1)


def calibrate(K,old):
    """For each absent transmitter, compare its winning rival to genuine names on the same gallery."""
    n=K.shape[1]//5
    require(K.shape==(6,5*n,5*n) and (old==0 or 5<=old<n-1),"Wrong support blocks")
    ix=np.arange(5*n).reshape(n,5)
    positive=[]
    negative=[]
    for absent in range(n):
        present=np.arange(n)!=absent
        count=old-int(absent<old)
        for f in range(5):
            training=np.delete(ix[present],f,axis=1).ravel()
            te=ix[:,f]
            models=band_span.fit(K[:,training][:,:,training],4)
            z=partial_identity.responses(models,K[:,te][:,:,training],K[:,te,te])
            data=scores(z,precision(models),count)
            positive.append(data[present,np.arange(n-1)])
            winning=z[absent].mean(0)
            negative.append(data[absent,winning==winning.max()].mean(0))
    a,b=np.concatenate(positive),np.stack(negative)
    cut=.5*(a.mean(0)+b.mean(0))
    scale=np.sqrt(.5*(a.var(0)+b.var(0))+1.e-10)
    return np.stack((cut,scale)),dict(true_mean=a.mean(0).tolist(),foreign_mean=b.mean(0).tolist(),
                 gap=((a.mean(0)-b.mean(0))/scale).tolist(),trials=[len(a),len(b)])


def policies(old,claim,rescue,extra):
    n=claim.shape[1]
    birth=(np.arange(n)>=old)&(old>0)
    masks=np.stack((birth,np.ones(n,dtype=bool),np.arange(n)<old),axis=-1)
    a=claim[:,:,None,None]+masks[:,:,None]*np.tanh(.5*extra[:,:,None,:])
    return np.maximum(a,np.tanh(.5*rescue[:,:,None,None])).reshape(len(claim),n,len(RULES))


def update(history,controls,extra):
    old=0 if history is None else history.shape[1]
    require(controls.shape==(*extra.shape[:2],len(REFERENCE)) and
            extra.shape[2]==len(MODES) and np.isfinite(extra).all() and np.isfinite(controls).all(),
            "Wrong blind evidence")
    gate=policies(old,controls[:,:,REFERENCE.index("tangent_link")],
                  controls[:,:,REFERENCE.index("clipped")],extra)
    if old:
        require(history.shape==(len(gate),old,len(ARMS)) and old<gate.shape[1],"Wrong prefix")
        gate[:,:old]=np.minimum(gate[:,:old],history[:,:,-len(RULES):])
    return np.concatenate((controls,extra,gate),axis=2)


class Bank:
    def __init__(self):
        self.ids=self.names=()
        self.cuts=[]

    def register(self,reference):
        n=len(reference.names)
        old=len(self.names)
        require(reference.space==pagr.SPACE and reference.names[:old]==self.names
                and reference.ids[:5*old]==self.ids and old<n
                and len(reference.stages)==len(self.cuts)+1,"Unmatched aligned PAGR enrollment")
        b=reference.stages[-1][0]
        cut,info=calibrate(b.gate.gram,old)
        self.cuts.append(cut)
        self.reference=reference
        self.names,self.ids=reference.names,reference.ids
        return info

    def save(self,file):
        with file.open("xb") as f:
            np.savez(f,space=SPACE,names=self.names,ids=self.ids,cuts=np.stack(self.cuts),
                     sizes=[len(b.names) for b,_ in self.reference.stages])

    @classmethod
    def load(cls,file,reference):
        out=cls()
        with np.load(file,allow_pickle=False) as f:
            cuts=f["cuts"]
            require(reference.space==pagr.SPACE and str(f["space"])==SPACE
                    and tuple(f["names"])==reference.names and tuple(f["ids"])==reference.ids
                    and list(f["sizes"])==[len(b.names) for b,_ in reference.stages]
                    and cuts.shape==(len(reference.stages),2,len(MODES))
                    and (cuts[:,1]>0).all() and np.isfinite(cuts).all(),"Stale anchor rules")
        out.names,out.ids=reference.names,reference.ids
        out.reference,out.cuts=reference,list(cuts)
        return out

    def verify_claim(self,feature,fields,name,*,space,arm=PRIMARY):
        require(space==INPUT and feature.shape==(pagr.parent.DEPTH,320) and arm in RULES,
                "Expected one PGT2-E pair and an anchor rule")
        short,_=pagr.split(fields[None])
        y=pagr.prev.cond.witness(short)
        j=self.names.index(name)
        old=0
        result=[]
        for (b,model),cut in zip(self.reference.stages,self.cuts,strict=True):
            n=len(b.names)
            if j<n:
                s,_,_,z=b.gate.full(feature[None])
                plane=b.table(s,z)[:,:,2]
                response=z[:,:6]
                cross=b.gate.kernel(feature[None],b.gate.bank)[0].mean(0)
                signal=model.fit.score(cross,y)
                t=(signal[:,:,1]-model.cut[1])/model.scale[1]
                rescue=pagr.prev.scores(signal,response,model.extra)[:,:,pagr.prev.DELETIONS.index("clipped")]
                extra=(scores(response,precision(b.gate.models),old)-cut[0])/cut[1]
                local=policies(old,plane+np.tanh(.5*t),rescue,extra)
                result.append(float(local[0,j,RULES.index(arm)]))
            old=n
        require(np.isfinite(result).all(),"Nonfinite anchor decision")
        value=min(result)
        return dict(candidate=name,margin=value,accepted=value>=0,output=name if value>=0 else None)


def run(path,config):
    import torch
    from experiments.pamf_phase2_practical.scalr_pilot import runtime
    from .predict import check,take
    c,rt,root=runtime(config)
    require(path=="osr" and c["verifier"]=="aligned_anchors","Wrong entry")
    cap=root.parent/c["aligned_run"]/"open_capsule"
    check(read(cap/"manifest.json"),c)
    src=root.parent/c["pagr_ref"]/path
    meta=read(src/"complete.json")
    require(meta["module"]==pagr.SPACE and meta["model_seed"]==c["seed"] and meta["parent"]==c["parent"]
            and not meta["query_fit"] and not meta["truth_read"] and all(meta[k]==c[k] for k in
            ("recovery_run","scope","recovery")),"Incompatible PAGR input")
    dst=root/path
    dst.mkdir()
    extract,probe=pagr.frontend(c,rt)
    seq=Bank()
    records=[]
    for n,sid in zip(c["stages"],c["splits"],strict=True):
        plane,state=src/f"plane-{n}.npz",src/f"state-{n}.npz"
        ref=pagr.Bank.load(state,plane)
        with np.load(cap/(sid+".npz"),allow_pickle=False) as data:
            ids,tx,_=take(data,c,sid,len(seq.names),n,seq.ids)
        require(ref.ids==seq.ids+tuple(ids) and ref.names==seq.names+tuple(tx),"Wrong PAGR records")
        start=perf_counter()
        stats=seq.register(ref)
        fit=perf_counter()-start
        file=dst/state.name
        seq.save(file)
        seq=Bank.load(file,ref)
        times=[]
        for _ in range(6):
            start=perf_counter()
            feature,fields=extract(probe)
            seq.verify_claim(feature[0],fields[0],seq.names[0],space=INPUT)
            torch.cuda.synchronize()
            times.append((perf_counter()-start)*1000.)
        records.append(dict(classes=n,split=sid,added=len(ids),support_feature_s=0.,fit_s=fit,
                     state_bytes=plane.stat().st_size+state.stat().st_size+file.stat().st_size,
                     incremental_state_bytes=file.stat().st_size,b1_median_ms=float(np.median(times[1:])),
                     b1_p95_ms=float(np.quantile(times[1:],.95)),**stats))
        print("ANCHORS_FROZEN",n,fit,flush=True)
    ids=table=None
    old=0
    for r,(bank,_),cut in zip(records,seq.reference.stages,seq.cuts,strict=True):
        n=len(bank.names)
        start=perf_counter()
        file=f"choices-{n}.npz"
        with np.load(src/file,allow_pickle=False) as f:
            if ids is None:
                ids=f["ids"]
                require(len(set(ids))==len(ids)==1728 and not set(ids).intersection(seq.ids),"Wrong IDs")
            require(str(f["space"])==pagr.SPACE and str(f["split"])==r["split"] and n==r["classes"]
                    and tuple(f["names"])==seq.names[:n] and np.array_equal(f["ids"],ids)
                    and tuple(f["arms"])==pagr.ARMS and not {"truth","y"}.intersection(f.files),
                    "Mismatched blind inputs")
            controls=f["scores"][:,:,[pagr.ARMS.index(k) for k in REFERENCE]]
            z=f["predictive"]
            require(z.shape==(len(ids),6,n),"Wrong six-view fields")
        pi=precision(bank.gate.models)
        values=np.concatenate([scores(z[i:i+64],pi,old) for i in range(0,len(ids),64)])
        table=update(table,controls,(values-cut[0])/cut[1])
        with (dst/file).open("xb") as f:
            np.savez(f,ids=ids,names=seq.names[:n],split=r["split"],arms=ARMS,space=SPACE,scores=table)
        old=n
        r.update(query_count=len(ids),decision_s=perf_counter()-start)
        print("ANCHORS_CHOICES",n,flush=True)
    write(dst/"complete.json",dict(module=SPACE,path=path,records=records,truth_read=False,query_fit=False,
          model_seed=c["seed"],parent=c["parent"],recovery=c["recovery"],scope=c["scope"],
          recovery_run=c["recovery_run"],pagr_ref=c["pagr_ref"],query_features_s=0.,
          modes=MODES,gpu=os.environ["CUDA_VISIBLE_DEVICES"],peak_cuda_mib=torch.cuda.max_memory_reserved()/2**20))


if __name__=="__main__":
    run(*sys.argv[1:])
