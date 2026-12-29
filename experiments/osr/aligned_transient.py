"""Apply new history rules to R180's unbound candidate tables, with no query re-encoding."""
import os
import sys
from time import perf_counter
import numpy as np
from experiments.pamf_phase2_practical.io import read,write,require
from . import aligned_anchors as paired,aligned_error_selection as source,transient_verifier as core
from .aligned_anchors import INPUT,current,historical,parent

SPACE="aligned-transient-paired-v1"
ARMS=core.ARMS+tuple("dura_"+k for k in core.ARMS)
PRIMARY=core.PRIMARY
SOURCE="20261230-phase2-osr-aligned-wisig-s2026092701-r180"


def load(file,ref):
    return paired.load(file,ref,core.Bank)


def verify(bank,ref,feature,fields,name,*,space,arm=PRIMARY):
    return paired.verify(bank,ref,feature,fields,name,space=space,arm=arm)


def unbound(file,ids,names,split):
    with np.load(file,allow_pickle=False) as z:
        require(set(z.files)=={"space","split","names","ids","scores","arms"} and
                str(z["space"])==source.SPACE and str(z["split"])==split and
                tuple(z["names"])==names and tuple(z["arms"])==source.ARMS and
                np.array_equal(ids,z["ids"]),"Wrong reference or bound scores")
        table=z["scores"]
    require(table.shape==(len(ids),len(names),len(source.ARMS)) and np.isfinite(table).all(),
            "Wrong all-name shape or values")
    return np.split(table,2,axis=2)


def run(path,config):
    import torch
    from experiments.pamf_phase2_practical.scalr_pilot import runtime
    from .aligned_predict import check_config
    from .predict import check,take
    c,rt,root=runtime(config)
    check_config(c)
    require(c["verifier"]=="aligned_transient" and path=="osr" and c["score_ref"]==SOURCE,
            "Wrong transient registration")
    cap=root.parent/c["aligned_run"]/"open_capsule"
    check(read(cap/"manifest.json"),c)
    a,b,d=paired.sources(c,root)
    src=root.parent/SOURCE/path
    meta=read(src/"complete.json")
    require(meta["module"]==source.SPACE and not meta["query_fit"] and not meta["truth_read"]
            and meta["model_seed"]==c["seed"] and all(meta[k]==c[k] for k in
            ("parent","recovery","recovery_run","scope","pagr_ref","dura_ref","dura_plane"))
            and [v["split"] for v in meta["records"]]==c["splits"],"Incompatible registration")
    dst=root/path
    dst.mkdir()
    extract,probe=current.frontend(c,rt)
    names=ids=()
    records=[]
    for n,sid in zip(c["stages"],c["splits"],strict=True):
        with np.load(cap/(sid+".npz"),allow_pickle=False) as z:
            extra,tx,_=take(z,c,sid,len(names),n,ids)
        names+=tuple(tx)
        ids+=tuple(extra)
        state=f"state-{n}.npz"
        info=[]
        for prefix,provider,main,second in (("",current.Bank,a/state,a/f"plane-{n}.npz"),
                                            ("dura-",historical.Bank,b/state,d/state)):
            ref=provider.load(main,second)
            require(ref.ids==ids and ref.names==names,"Mismatched registered support")
            start=perf_counter()
            bank=load(src/(prefix+state),ref)
            file=dst/(prefix+state)
            bank.save(file)
            bank=load(file,ref)
            info.append(dict(load_s=perf_counter()-start,fit_s=0.,incremental_state_bytes=file.stat().st_size,
                        state_bytes=main.stat().st_size+second.stat().st_size+file.stat().st_size))
            if not prefix:
                times=[]
                for _ in range(6):
                    tic=perf_counter()
                    f,h=extract(probe)
                    verify(bank,ref,f[0],h[0],names[0],space=INPUT)
                    torch.cuda.synchronize()
                    times.append((perf_counter()-tic)*1000.)
        records.append(dict(classes=n,split=sid,added=len(extra),support_feature_s=0.,replay_s=0.,
                            b1_median_ms=float(np.median(times[1:])),b1_p95_ms=float(np.quantile(times[1:],.95)),
                            historical=info[1],**info[0]))
        print("FROZEN_REUSE",n,flush=True)
    query_ids=None
    for row in records:
        n=row["classes"]
        label=f"choices-{n}.npz"
        tic=perf_counter()
        if query_ids is None:
            with np.load(src/label,allow_pickle=False) as z:
                query_ids=z["ids"]
            require(len(set(query_ids))==len(query_ids)==1728 and not set(ids).intersection(query_ids),
                    "Unmatched physical IDs")
        left,right=unbound(src/label,query_ids,names[:n],row["split"])
        start=perf_counter()
        x=core.readout(left)
        mid=perf_counter()
        y=core.readout(right)
        row.update(query_count=len(query_ids),source_read_s=start-tic,decision_s=mid-start,
                   historical_decision_s=perf_counter()-mid)
        with (dst/label).open("xb") as file:
            np.savez(file,ids=query_ids,names=names[:n],split=row["split"],arms=ARMS,
                     space=SPACE,scores=np.concatenate((x,y),axis=2))
        print("TRANSIENT_CHOICES",n,flush=True)
    write(dst/"complete.json",dict(module=SPACE,path=path,records=records,truth_read=False,query_fit=False,
          model_seed=c["seed"],parent=c["parent"],recovery=c["recovery"],scope=c["scope"],
          recovery_run=c["recovery_run"],pagr_ref=c["pagr_ref"],dura_ref=c["dura_ref"],dura_plane=c["dura_plane"],
          score_ref=SOURCE,query_features_s=0.,modes=core.WAYS,gpu=os.environ["CUDA_VISIBLE_DEVICES"],
          peak_cuda_mib=torch.cuda.max_memory_reserved()/2**20))


if __name__=="__main__":
    run(*sys.argv[1:])
