"""Time prepared verification and compare it with frozen all-name scores on the same packets."""
import os
import sys
from time import perf_counter
import numpy as np
from experiments.pamf_phase2_practical.io import read,write,require
from . import aligned_anchors as paired, aligned_transient as previous, prepared_osr as fast
from .aligned_anchors import INPUT,current,historical,parent

SPACE="aligned-prepared-v1"
RULES=(fast.LOCKED,fast.OUT,fast.TRANSIENT)
ARMS=RULES+tuple("original_"+k for k in RULES)+tuple("dura_"+k for k in RULES)
PRIMARY=fast.LOCKED
SOURCE="20261230-phase2-osr-aligned-wisig-s2026092701-r181"


def load(file,ref,*,space,arm=PRIMARY):
    bank=None if arm==fast.LOCKED else previous.load(file,ref)
    return fast.Prepared(ref,bank,space=space,arm=arm)


def frozen(file,ids,names,split):
    with np.load(file,allow_pickle=False) as z:
        require(set(z.files)=={"space","split","names","ids","scores","arms"} and
                str(z["space"])==previous.SPACE and str(z["split"])==split and
                tuple(z["names"])==names and tuple(z["arms"])==previous.ARMS and
                np.array_equal(ids,z["ids"]),"Expected R181 unbound table")
        table=z["scores"]
    require(table.shape==(len(ids),len(names),len(previous.ARMS)) and np.isfinite(table).all(),
            "Invalid frozen scores")
    return table[:,:,[previous.ARMS.index(p+k) for p in ("","dura_") for k in RULES]]


def latency(sample):
    return dict(count=len(sample),median_ms=float(np.median(sample)),p95_ms=float(np.quantile(sample,.95)))


def paired_bench(ref,bank,feature,fields,space,*,full):
    records=[]
    n=len(ref.names)
    for arm in RULES:
        start=perf_counter()
        cache=fast.Prepared(ref,None if arm==fast.LOCKED else bank,space=space,arm=arm)
        setup=perf_counter()-start
        reps=(12 if n==26 else 3) if full else 1
        for j in (0,n-1):
            original,prepared=[],[]
            maximum=0.
            for i in range(reps+1):
                def before():
                    return previous.verify(bank,ref,feature,fields,ref.names[j],space=space,arm=arm)
                def after():
                    return cache.verify(feature,fields,ref.names[j],space=space)
                results=[]
                order=((before,original),(after,prepared))
                for fn,target in (order if i%2 else order[::-1]):
                    tic=perf_counter()
                    v=fn()
                    elapsed=1000*(perf_counter()-tic)
                    results.append(v)
                    if i:
                        target.append(elapsed)
                a,b=results
                maximum=max(maximum,abs(a["margin"]-b["margin"]))
                require(a["output"]==b["output"] and maximum<=1.e-7,"Synthetic verification mismatch")
            records.append(dict(arm=arm,index=j,original=latency(original),prepared=latency(prepared),
                                max_diff=maximum,setup_s=setup,cache_bytes=cache.extra_bytes))
    return records


def run(path,config):
    import torch
    from experiments.pamf_phase2_practical.scalr_pilot import runtime
    from .aligned_predict import check_config
    from .predict import check,take
    c,rt,root=runtime(config)
    check_config(c)
    require(c["verifier"]=="aligned_prepared" and path=="osr" and c["score_ref"]==SOURCE,
            "Wrong deployment evaluation")
    cap=root.parent/c["aligned_run"]/"open_capsule"
    check(read(cap/"manifest.json"),c)
    a,b,d=paired.sources(c,root)
    src=root.parent/SOURCE/path
    meta=read(src/"complete.json")
    require(meta["module"]==previous.SPACE and not meta["query_fit"] and not meta["truth_read"]
            and meta["model_seed"]==c["seed"] and all(meta[k]==c[k] for k in
            ("parent","recovery","recovery_run","scope","pagr_ref","dura_ref","dura_plane"))
            and [v["split"] for v in meta["records"]]==c["splits"],"Wrong R181 inputs")
    dst=root/path
    dst.mkdir()
    extract,probe=current.frontend(c,rt)
    feature,fields=extract(probe)
    names=ids=()
    rows=[]
    for n,sid in zip(c["stages"],c["splits"],strict=True):
        with np.load(cap/(sid+".npz"),allow_pickle=False) as z:
            extra,tx,_=take(z,c,sid,len(names),n,ids)
        names+=tuple(tx)
        ids+=tuple(extra)
        state=f"state-{n}.npz"
        info=[]
        for prefix,provider,main,second,space in (("",current.Bank,a/state,a/f"plane-{n}.npz",INPUT),
                                                ("dura-",historical.Bank,b/state,d/state,parent.SPACE)):
            ref=provider.load(main,second)
            require(ref.ids==ids and ref.names==names,"Mismatched prefix")
            tic=perf_counter()
            bank=previous.load(src/(prefix+state),ref)
            file=dst/(prefix+state)
            bank.save(file)
            bank=previous.load(file,ref)
            cost=perf_counter()-tic
            bench=paired_bench(ref,bank,feature[0],fields[0],space,full=not prefix)
            info.append(dict(load_s=cost,fit_s=0.,state_bytes=main.stat().st_size+second.stat().st_size,
                             incremental_state_bytes=file.stat().st_size,bench=bench))
            if not prefix:
                prepared=fast.Prepared(ref,space=space)
                before,after,front=[],[],[]
                for i in range(1+(8 if n==26 else 3)):
                    for use in ((True,False) if i%2 else (False,True)):
                        torch.cuda.synchronize()
                        start=perf_counter()
                        f,h=extract(probe)
                        torch.cuda.synchronize()
                        middle=perf_counter()
                        if use:
                            prepared.verify(f[0],h[0],names[0],space=space)
                        else:
                            previous.verify(bank,ref,f[0],h[0],names[0],space=space,arm=fast.LOCKED)
                        torch.cuda.synchronize()
                        if i:
                            (after if use else before).append(1000*(perf_counter()-start))
                            front.append(1000*(middle-start))
                del prepared
        rows.append(dict(classes=n,split=sid,added=len(extra),support_feature_s=0.,replay_s=0.,
                         b1_median_ms=latency(after)["median_ms"],b1_p95_ms=latency(after)["p95_ms"],
                         original_b1=latency(before),frontend_b1=latency(front),historical=info[1],**info[0]))
        print("PREPARED_BENCH",n,latency(before),latency(after),flush=True)
    with np.load(cap/"query.npz",allow_pickle=False) as z:
        require(set(z.files)=={"ids","iq"} and z["iq"].shape==(1728,2,256),"Unexpected received records")
        query_ids=z["ids"]
        require(len(set(query_ids))==len(query_ids)==1728 and not set(query_ids).intersection(ids),
                "Mismatched physical IDs")
        tic=perf_counter()
        features,fields=extract(z["iq"])
        torch.cuda.synchronize()
        extract_s=perf_counter()-tic
    for row in rows:
        n=row["classes"]
        label=f"choices-{n}.npz"
        tic=perf_counter()
        ref=current.Bank.load(a/f"state-{n}.npz",a/f"plane-{n}.npz")
        table=frozen(src/label,query_ids,ref.names,row["split"])
        prepared=load(dst/f"state-{n}.npz",ref,space=INPUT,arm=fast.TRANSIENT)
        start=perf_counter()
        computed=np.concatenate([prepared.all_scores(features[i:i+64],fields[i:i+64],space=INPUT)
                                 for i in range(0,len(features),64)])
        elapsed=perf_counter()-start
        # Record discrepancies without selecting an input, threshold, score or model from them.
        expected=table[:,:,:len(RULES)]
        row.update(query_count=len(query_ids),source_read_s=start-tic,decision_s=elapsed,
                   historical_decision_s=0.,comparisons=len(query_ids)*n,
                   max_diff=np.max(abs(expected-computed),axis=(0,1)).tolist(),
                   changes=((expected>=0)!=(computed>=0)).sum((0,1)).tolist())
        with (dst/label).open("xb") as file:
            np.savez(file,ids=query_ids,names=ref.names,split=row["split"],arms=ARMS,space=SPACE,
                     scores=np.concatenate((computed,table),axis=2))
        print("PREPARED_CHOICES",n,row["comparisons"],row["max_diff"],row["changes"],flush=True)
    write(dst/"complete.json",dict(module=SPACE,path=path,records=rows,truth_read=False,query_fit=False,
          model_seed=c["seed"],parent=c["parent"],recovery=c["recovery"],scope=c["scope"],
          recovery_run=c["recovery_run"],pagr_ref=c["pagr_ref"],dura_ref=c["dura_ref"],dura_plane=c["dura_plane"],
          score_ref=SOURCE,query_features_s=extract_s,modes=RULES,gpu=os.environ["CUDA_VISIBLE_DEVICES"],
          peak_cuda_mib=torch.cuda.max_memory_reserved()/2**20))


if __name__=="__main__":
    run(*sys.argv[1:])
