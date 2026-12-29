"""Run the same enrollment and decision functions on two frozen, paired frontends."""
import os
import sys
from time import perf_counter

import numpy as np
from experiments.pamf_phase2_practical.io import read,write,require
from . import aligned_pagr as current, aligned_factorized as historical, anchor_verifier as core
from .aligned_pagr import INPUT
from .aligned_factorized import parent,prev,split

SPACE="aligned-anchors-paired-v1"
ARMS=core.ARMS+tuple("dura_"+k for k in core.ARMS)
PRIMARY=core.PRIMARY


def frames(reference,feature,fields,name):
    """Convert a registered six-view feature extractor into the OSR input contract."""
    short,_=split(fields[None])
    y=prev.cond.witness(short)
    j=reference.names.index(name)
    for b,model in reference.stages:
        if j>=len(b.names):
            yield None
            continue
        s,_,_,z=b.gate.full(feature[None])
        cross=b.gate.kernel(feature[None],b.gate.bank)[0].mean(0)
        signal=model.fit.score(cross,y)
        t=(signal[:,:,1]-model.cut[1])/model.scale[1]
        rescue=prev.scores(signal,z[:,:6],model.extra)[:,:,prev.DELETIONS.index("clipped")]
        yield z[0,:6],b.table(s,z)[0,:,2]+np.tanh(.5*t[0]),rescue[0]


def load(file,ref,kind=core.Bank):
    bank=kind.load(file,ref.names,ref.ids,[len(b.names) for b,_ in ref.stages],space=ref.space)
    if hasattr(bank,"bind_support"):
        bank.bind_support(ref)
    return bank


def verify(bank,ref,feature,fields,name,*,space,arm=PRIMARY):
    require((space,ref.space) in ((INPUT,current.SPACE),(parent.SPACE,historical.SPACE))
            and ref.names==bank.names and ref.ids==bank.ids
            and feature.shape==(parent.DEPTH,320),"Wrong paired observations")
    extra={"probe":feature[:16]} if hasattr(bank,"score_shots") else {}
    return bank.verify(name,frames(ref,feature,fields,name),space=ref.space,arm=arm,**extra)


def sources(c,root):
    a,b,d=[root.parent/c[k]/"osr" for k in ("pagr_ref","dura_ref","dura_plane")]
    for src,space in ((a,current.SPACE),(b,historical.SPACE),(d,parent.SPACE)):
        meta=read(src/"complete.json")
        require(meta["module"]==space and meta["model_seed"]==c["seed"] and meta["parent"]==c["parent"]
                and not meta["query_fit"] and not meta["truth_read"]
                and [v["split"] for v in meta["records"]]==c["splits"],"Incompatible frozen inputs")
        if src==a:
            require(all(meta[k]==c[k] for k in ("recovery_run","scope","recovery")),"Wrong PGT2-E")
        if src==b:
            require(meta["support_and_blind_inputs"]==c["dura_plane"],"Wrong historical bank")
    return a,b,d


def blind(src,name,expected_space,ids,names,sid,arms=None):
    with np.load(src/name,allow_pickle=False) as f:
        require(str(f["space"])==expected_space and str(f["split"])==sid and tuple(f["names"])==names
                and np.array_equal(f["ids"],ids) and not {"truth","y"}.intersection(f.files),
                "Mismatched blind inputs")
        if arms is None:
            return None,f["predictive"][:,:6]
        require(tuple(f["arms"])==arms,"Unexpected controls")
        table=f["scores"][:,:,[arms.index(k) for k in core.REFERENCE]]
        return table,f["predictive"] if "predictive" in f.files else None


def step(bank,i,z,controls,prior,method=core,*,probe=None):
    n=bank.sizes[i]
    old=bank.sizes[i-1] if i else 0
    require(z.shape==(len(controls),6,n),"Wrong six-view fields")
    if hasattr(bank,"score_shots"):
        require(probe is not None,"Missing raw probe")
        return bank.score_shots(i,z,controls,prior,probe)
    if hasattr(bank,"score_gallery"):
        return bank.score_gallery(i,z,controls,prior)
    values=np.concatenate([bank.evidence(z[j:j+64],bank.pi[i],old,bank.cuts[i]) for j in range(0,len(z),64)])
    if hasattr(bank,"update_gallery"):
        return bank.update_gallery(prior,controls,values,modes=method.MODES,cut=bank.cuts[i])
    return core.update(prior,controls,values,modes=method.MODES)


def raw_inputs(file,ids,extract):
    with np.load(file,allow_pickle=False) as f:
        require(set(f.files)=={"iq","ids"} and f["iq"].shape==(len(ids),2,256)
                and np.array_equal(f["ids"],ids),"Unpaired raw observations")
        iq=f["iq"]
        require(iq.dtype==np.float32 and np.isfinite(iq).all(),"Invalid raw input")
    return extract(iq)


def run(path,config,*,method=core,verifier="aligned_anchors",space=SPACE):
    import torch
    from experiments.pamf_phase2_practical.scalr_pilot import runtime
    from .predict import check,take
    c,rt,root=runtime(config)
    require(path=="osr" and c["verifier"]==verifier,"Wrong entry")
    arms=method.ARMS+tuple("dura_"+k for k in method.ARMS)
    cap=root.parent/c["aligned_run"]/"open_capsule"
    check(read(cap/"manifest.json"),c)
    a,b,d=sources(c,root)
    dst=root/path
    dst.mkdir()
    with_views=hasattr(method.Bank,"score_shots")
    extract,probe,*adapters=current.frontend(c,rt,include_views=with_views)
    banks=[method.Bank(),method.Bank()]
    records=[]
    for n,sid in zip(c["stages"],c["splits"],strict=True):
        state=f"state-{n}.npz"
        plane=a/f"plane-{n}.npz"
        with np.load(cap/(sid+".npz"),allow_pickle=False) as data:
            ids,tx,_=take(data,c,sid,len(banks[0].names),n,banks[0].ids)
        replay={}
        replay_s=0.
        if hasattr(method,"nominate"):
            start=perf_counter()
            prior=banks[0]
            replay["proposals"]=method.nominate(config,len(prior.names),n,
                                                prior.names+tuple(tx),prior.ids+tuple(ids))
            replay_s=perf_counter()-start
            print("ENROLLMENT_REPLAY",len(prior.names),n,0 if not prior.names else len(ids),replay_s,flush=True)
        info=[]
        for i,(provider,source,base) in enumerate(((current.Bank,a/state,plane),(historical.Bank,b/state,d/state))):
            ref=provider.load(source,base)
            bank=banks[i]
            require(ref.ids==bank.ids+tuple(ids) and ref.names==bank.names+tuple(tx),"Wrong support records")
            start=perf_counter()
            if with_views:
                bank.bind_support(ref)
            stats=bank.register(ref.stages[-1][0].gate.gram,ref.names,ref.ids,space=ref.space,**replay)
            fit=perf_counter()-start
            file=dst/(("dura-" if i else "")+state)
            bank=load_after_save(bank,file,ref)
            banks[i]=bank
            info.append(dict(fit_s=fit,state_bytes=base.stat().st_size+source.stat().st_size+file.stat().st_size,
                             incremental_state_bytes=file.stat().st_size,**stats))
            if not i:
                times=[]
                for _ in range(6):
                    start=perf_counter()
                    feature,fields=extract(probe)
                    verify(bank,ref,feature[0],fields[0],bank.names[0],space=INPUT,arm=method.PRIMARY)
                    torch.cuda.synchronize()
                    times.append((perf_counter()-start)*1000.)
        records.append(dict(classes=n,split=sid,added=len(ids),support_feature_s=0.,replay_s=replay_s,
                     b1_median_ms=float(np.median(times[1:])),b1_p95_ms=float(np.quantile(times[1:],.95)),
                     historical=info[1],**info[0]))
        print("ANCHORS_FROZEN",n,info[0]["fit_s"],info[1]["fit_s"],flush=True)
    ids=first=second=raw=None
    extract_s=0.
    for i,r in enumerate(records):
        n,sid=r["classes"],r["split"]
        start=perf_counter()
        file=f"choices-{n}.npz"
        names=banks[0].names[:n]
        if ids is None:
            with np.load(a/file,allow_pickle=False) as f:
                ids=f["ids"]
            require(len(set(ids))==len(ids)==1728 and not set(ids).intersection(banks[0].ids),"Wrong IDs")
            if with_views:
                tic=perf_counter()
                raw=raw_inputs(cap/"query.npz",ids,adapters[0])
                extract_s=perf_counter()-tic
                start+=extract_s
        u,z=blind(a,file,current.SPACE,ids,names,sid,current.ARMS)
        v,_=blind(b,file,historical.SPACE,ids,names,sid,historical.ARMS)
        _,w=blind(d,file,parent.SPACE,ids,names,sid)
        tic=perf_counter()
        first=step(banks[0],i,z,u,first,method,probe=raw)
        mid=perf_counter()
        second=step(banks[1],i,w,v,second,method,probe=raw)
        r.update(query_count=len(ids),decision_s=mid-tic,historical_decision_s=perf_counter()-mid,
                 source_read_s=tic-start)
        with (dst/file).open("xb") as f:
            np.savez(f,ids=ids,names=names,split=sid,arms=arms,space=space,
                     scores=np.concatenate((first,second),axis=-1))
        print("ANCHORS_CHOICES",n,flush=True)
    write(dst/"complete.json",dict(module=space,path=path,records=records,truth_read=False,query_fit=False,
          model_seed=c["seed"],parent=c["parent"],recovery=c["recovery"],scope=c["scope"],
          recovery_run=c["recovery_run"],pagr_ref=c["pagr_ref"],dura_ref=c["dura_ref"],
          dura_plane=c["dura_plane"],query_features_s=extract_s,modes=method.MODES,
          gpu=os.environ["CUDA_VISIBLE_DEVICES"],peak_cuda_mib=torch.cuda.max_memory_reserved()/2**20))


def load_after_save(bank,file,ref):
    bank.save(file)
    return load(file,ref,type(bank))


if __name__=="__main__":
    run(*sys.argv[1:])
