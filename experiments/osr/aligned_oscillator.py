"""Joint clock and identity verification with frozen R181 input tables."""
import os
import sys
from time import perf_counter

import numpy as np
from experiments.pamf_phase2_practical.io import read,write,require
from . import aligned_anchors as paired, aligned_transient as prev, prepared_osr as fast
from . import oscillator_verifier as core

SPACE="aligned-register-clock-v1"
SOURCE="20261230-phase2-osr-aligned-wisig-s2026092701-r181"
BASES=("locked_clipped","review_direct_out",prev.PRIMARY)
CONTROL=prev.core.source.prev.ARMS+BASES[1:]
RAW=tuple("clock_"+k for k in core.METHODS)
RULES=tuple(a+"_clock_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_clock_extra"


def unbound(file,ids,names,split):
    with np.load(file,allow_pickle=False) as z:
        require(set(z.files)=={"space","split","names","ids","scores","arms"} and
                str(z["space"])==prev.SPACE and str(z["split"])==split and
                tuple(z["names"])==names and tuple(z["arms"])==prev.ARMS and
                np.array_equal(ids,z["ids"]),"Expected a frozen unbound comparison")
        table=z["scores"]
    require(table.shape==(len(ids),len(names),len(prev.ARMS)) and np.isfinite(table).all(),
            "Wrong parent score dimensions")
    return tuple(table[:,:,[prev.ARMS.index(pre+k) for k in CONTROL]] for pre in ("","dura_"))


def fuse(control,raw):
    terms=[core.combine(control[:,:,CONTROL.index(k),None],raw) for k in BASES]
    return np.concatenate((control,raw,*terms),axis=2)


def run(path,config,*,method=core,verifier="aligned_oscillator",space=SPACE,arms=ARMS,enrollment=None,adapter=None,
        fusion=fuse):
    import torch
    from experiments.pamf_phase2_practical.scalr_pilot import runtime
    from .aligned_predict import check_config
    from .predict import check,take
    c,rt,root=runtime(config)
    check_config(c)
    require(c["verifier"]==verifier and path=="osr" and c["score_ref"]==SOURCE,
            "Wrong experiment")
    cap=root.parent/c["aligned_run"]/"open_capsule"
    check(read(cap/"manifest.json"),c)
    a,_,_=paired.sources(c,root)
    src=root.parent/SOURCE/path
    meta=read(src/"complete.json")
    require(meta["module"]==prev.SPACE and not meta["query_fit"] and not meta["truth_read"]
            and meta["model_seed"]==c["seed"] and all(meta[k]==c[k] for k in
            ("parent","recovery","recovery_run","scope","pagr_ref","dura_ref","dura_plane"))
            and [v["split"] for v in meta["records"]]==c["splits"],"Wrong score source")
    dst=root/path
    dst.mkdir()
    if adapter is None:
        extract,probe=paired.current.frontend(c,rt)
        def observe(x):
            return x
    else:
        extract,probe,observe=paired.current.frontend(c,rt,raw_adapter=adapter)
    rows=[]
    bank=method.Bank()
    for n,sid in zip(c["stages"],c["splits"],strict=True):
        with np.load(cap/(sid+".npz"),allow_pickle=False) as z:
            ids,tx,iq=take(z,c,sid,len(bank.names),n,bank.ids)
        tic=perf_counter()
        extra={} if enrollment is None else dict(proposals=enrollment(
            config,len(bank.names),n,bank.names+tuple(tx),bank.ids+tuple(ids)))
        observed=observe(iq)
        support_feature_s=perf_counter()-tic if adapter else 0.
        stats=bank.register(observed,tx,ids,space=c["capsule"],**extra)
        fit=perf_counter()-tic
        state=f"state-{n}.npz"
        file=dst/state
        bank.save(file)
        tic=perf_counter()
        bank=method.Bank.load(file,bank.names,bank.ids,space=c["capsule"])
        load_s=perf_counter()-tic
        ref=paired.current.Bank.load(a/state,a/f"plane-{n}.npz")
        require(bank.ids==ref.ids and bank.names==ref.names,"Unmatched support")
        gate=fast.Prepared(ref,space=paired.INPUT)
        times,added=[],[]
        for _ in range(6):
            start=perf_counter()
            feature,fields=extract(probe)
            margin=gate.verify(feature[0],fields[0],bank.names[0],space=paired.INPUT)["margin"]
            torch.cuda.synchronize()
            middle=perf_counter()
            bank.verify(observe(probe)[0],bank.names[0],margin,space=c["capsule"])
            end=perf_counter()
            times.append((end-start)*1000)
            added.append((end-middle)*1000)
        total=file.stat().st_size+(a/state).stat().st_size+(a/f"plane-{n}.npz").stat().st_size
        rows.append(dict(classes=n,split=sid,added=len(tx),support_feature_s=support_feature_s,fit_s=fit,load_s=load_s,
                    b1_median_ms=float(np.median(times[1:])),b1_p95_ms=float(np.quantile(times[1:],.95)),
                    extra_ms=float(np.median(added[1:])),state_bytes=total,incremental_state_bytes=file.stat().st_size,
                    calibration=stats))
        print("CLOCK_FROZEN",n,fit,flush=True)
    with np.load(cap/"query.npz",allow_pickle=False) as data:
        require(set(data.files)=={"ids","iq"} and data["iq"].shape==(1728,2,256),"Wrong query view")
        qid=data["ids"]
        require(len(set(qid))==len(qid)==1728 and not set(qid).intersection(bank.ids),"Wrong query IDs")
        tic=perf_counter()
        x,err=method.measure(observe(data["iq"]))
        extract_s=perf_counter()-tic
    for row in rows:
        n=row["classes"]
        tic=perf_counter()
        current=method.Bank.load(dst/f"state-{n}.npz",bank.names[:n],bank.ids[:5*n],space=c["capsule"])
        label=f"choices-{n}.npz"
        left,right=unbound(src/label,qid,current.names,row["split"])
        start=perf_counter()
        raw=method.scores(current.model,x,err)
        mid=perf_counter()
        result=np.concatenate((fusion(left,raw),fusion(right,raw)),axis=2)
        row.update(query_count=len(qid),source_read_s=start-tic,decision_s=perf_counter()-start,shared_s=mid-start)
        require(np.isfinite(result).all(),"Invalid blind evidence")
        with (dst/label).open("xb") as f:
            np.savez(f,ids=qid,names=current.names,split=row["split"],arms=arms,space=space,scores=result)
        print("CLOCK_CHOICES",n,row["decision_s"],flush=True)
    # Aggregate measurement diagnostics are calculated separately, after binding and scoring.
    with (dst/"observations.npz").open("xb") as f:
        np.savez(f,ids=qid,x=x,error=err)
    write(dst/"complete.json",dict(module=space,path=path,records=rows,truth_read=False,query_fit=False,
          model_seed=c["seed"],parent=c["parent"],recovery=c["recovery"],scope=c["scope"],
          recovery_run=c["recovery_run"],pagr_ref=c["pagr_ref"],dura_ref=c["dura_ref"],dura_plane=c["dura_plane"],
          score_ref=SOURCE,query_features_s=extract_s,modes=method.METHODS,clock_version=method.VERSION,
          gpu=os.environ["CUDA_VISIBLE_DEVICES"],peak_cuda_mib=torch.cuda.max_memory_reserved()/2**20))


if __name__=="__main__":
    run(*sys.argv[1:])
