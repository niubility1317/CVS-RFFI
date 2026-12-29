"""Share a single native PAMF pass between the OSR base and its enrollment-history evidence."""
import os
import sys
from time import perf_counter
import numpy as np
from experiments.pamf_phase2_practical.io import read,write,require
from . import aligned_anchors as paired,aligned_pagr as front,aligned_joint_history as prior
from . import shared_readout_verifier as single,joint_history_verifier as history
from .aligned_prepared import latency

SOURCE="20261230-phase2-osr-aligned-wisig-s2026092701-r215"
SPACE="aligned-osr-shared-readout-v1"
ARMS=single.RULES+tuple(pre+k for pre in ("original_","dura_") for k in single.RULES)
PRIMARY="locked_history_paired"


def reference(file,ids,names,sid):
    with np.load(file,allow_pickle=False) as z:
        require(set(z.files)=={"ids","names","split","arms","space","scores"}
                and str(z["space"])==prior.SPACE and tuple(z["arms"])==prior.ARMS and str(z["split"])==sid
                and tuple(z["names"])==names and np.array_equal(ids,z["ids"]),"Wrong R215 blind table")
        t=z["scores"]
    require(t.shape==(len(ids),len(names),len(prior.ARMS)) and np.isfinite(t).all(),"Invalid reference")
    return t[:,:,[prior.ARMS.index(pre+k) for pre in ("","dura_") for k in single.RULES]]


def bench(endpoint,extract,observe,probe):
    import torch
    n=len(endpoint.names)
    separate,shared,discrepancy=[],[],[]
    for i in range(1+(8 if n==26 else 4)):
        name=endpoint.names[0 if i%4 in (1,2) else -1]
        for together in ((True,False) if i%2 else (False,True)):
            torch.cuda.synchronize()
            t=perf_counter()
            if together:
                y=endpoint.verify(probe[0],name,space=front.INPUT)
            else:
                x,h=extract(probe)
                margin=endpoint.base.verify(x[0],h[0],name,space=front.INPUT)["margin"]
                a=endpoint.extra.verify(observe(probe)[0],name,margin,space=endpoint.side,method="paired")
            torch.cuda.synchronize()
            if i:
                (shared if together else separate).append(1000.*(perf_counter()-t))
        discrepancy.append(abs(y["margin"]-a["margin"]))
        require(y["output"]==a["output"] and discrepancy[-1]<1.e-7,"B1 shared smoke diverged")
    return latency(separate),latency(shared),max(discrepancy)


def run(path,config):
    import torch
    from experiments.pamf_phase2_practical.scalr_pilot import runtime
    from .aligned_predict import check_config
    from .predict import check,take
    c,rt,root=runtime(config)
    check_config(c)
    require(c["verifier"]=="aligned_shared_readout" and path=="osr" and c["history_ref"]==SOURCE,
            "Wrong history comparison")
    cap=root.parent/c["aligned_run"]/"open_capsule"
    check(read(cap/"manifest.json"),c)
    paired.sources(c,root)
    src=root.parent/SOURCE/path
    meta=read(src/"complete.json")
    require(meta["module"]==prior.SPACE and not meta["truth_read"] and not meta["query_fit"]
            and meta["model_seed"]==c["seed"] and all(meta[k]==c[k] for k in
            ("parent","recovery","recovery_run","scope","pagr_ref","dura_ref","dura_plane","score_ref"))
            and [v["split"] for v in meta["records"]]==c["splits"],"Unexpected comparison version")
    dst=root/path
    dst.mkdir()
    extract,probe,observe,joint=front.frontend(c,rt,raw_adapter=history.encode,share_raw=True)
    f,h,x=joint(probe)
    original=observe(probe)
    require(x.shape==original.shape and np.allclose(x,original,rtol=1.e-6,atol=1.e-7),"Shared native smoke failed")
    print("SHARED_SMOKE_PASS",float(abs(x-original).max()),flush=True)
    base,extra=front.Bank(),history.Bank()
    params=front.basis(root,c)
    records=[]
    for n,sid in zip(c["stages"],c["splits"],strict=True):
        with np.load(cap/(sid+".npz"),allow_pickle=False) as z:
            ids,tx,iq=take(z,c,sid,len(extra.names),n,extra.ids)
        require((list(extra.names)+tx)[:6]==rt["old_classes"],"Wrong base names")
        tic=perf_counter()
        f,h,x=joint(iq)
        mid=perf_counter()
        base.register(f,h,tx,ids,space=front.INPUT,params=params if not extra.names else None)
        extra.register(x,tx,ids,space=single.key(c["capsule"],front.INPUT))
        fit=perf_counter()-mid
        first,plane,added=(dst/f"{k}-{n}.npz" for k in ("base","plane","state"))
        base.save_pair(first,plane)
        extra.save(added)
        start=perf_counter()
        endpoint=single.load_pagr(dst,n,joint,capsule=c["capsule"])
        load_s=perf_counter()-start
        require(endpoint.names==extra.names and endpoint.ids==extra.ids,"Stale snapshot")
        before,after,err=bench(endpoint,extract,observe,probe)
        independent=endpoint.block(*joint(probe),space=front.INPUT)
        for j in (0,n-1):
            for method in single.METHODS:
                q=endpoint.verify(probe[0],extra.names[j],space=front.INPUT,method=method)
                b=independent[0,j,single.RULES.index("locked_history_"+method)]
                require(abs(q["margin"]-b)<1.e-7 and q["accepted"]==(b>=0),"Single/block mismatch")
        records.append(dict(classes=n,split=sid,added=len(tx),support_feature_s=mid-tic,fit_s=fit,load_s=load_s,
              b1_median_ms=after["median_ms"],b1_p95_ms=after["p95_ms"],before=before,after=after,
              probe_error=err,cache_bytes=endpoint.base.extra_bytes,incremental_state_bytes=added.stat().st_size,
              state_bytes=sum(p.stat().st_size for p in (first,plane,added))))
        print("SHARED_FROZEN",n,fit,before,after,flush=True)
    with np.load(cap/"query.npz",allow_pickle=False) as data:
        require(set(data.files)=={"ids","iq"} and data["iq"].shape==(1728,2,256),"Wrong query view")
        qid=data["ids"]
        require(len(set(qid))==len(qid)==1728 and not set(qid).intersection(extra.ids),"Wrong physical IDs")
        tic=perf_counter()
        f,h,x=joint(data["iq"])
        extract_s=perf_counter()-tic
    for row in records:
        n=row["classes"]
        sid=row["split"]
        label=f"choices-{n}.npz"
        current=single.load_pagr(dst,n,joint,capsule=c["capsule"])
        t=perf_counter()
        result=np.concatenate([current.block(f[i:i+64],h[i:i+64],x[i:i+64],space=front.INPUT)
                               for i in range(0,len(qid),64)])
        elapsed=perf_counter()-t
        old=reference(src/label,qid,current.names,sid)
        check_ref=old[:,:,:len(single.RULES)]
        row.update(query_count=len(qid),decision_s=elapsed,comparisons=len(qid)*n,
                   max_diff=abs(result-check_ref).max((0,1)).tolist(),
                   changes=((result>=0)!=(check_ref>=0)).sum((0,1)).tolist())
        with (dst/label).open("xb") as stream:
            np.savez(stream,ids=qid,names=current.names,split=sid,arms=ARMS,space=SPACE,
                     scores=np.concatenate((result,old),axis=2))
        print("SHARED_CHOICES",n,row["max_diff"],row["changes"],flush=True)
    write(dst/"complete.json",dict(module=SPACE,path=path,records=records,truth_read=False,query_fit=False,
          model_seed=c["seed"],parent=c["parent"],recovery=c["recovery"],scope=c["scope"],
          recovery_run=c["recovery_run"],pagr_ref=c["pagr_ref"],dura_ref=c["dura_ref"],dura_plane=c["dura_plane"],
          score_ref=c["score_ref"],history_ref=SOURCE,query_features_s=extract_s,modes=single.RULES,
          gpu=os.environ["CUDA_VISIBLE_DEVICES"],peak_cuda_mib=torch.cuda.max_memory_reserved()/2**20))


if __name__=="__main__":
    run(*sys.argv[1:])
