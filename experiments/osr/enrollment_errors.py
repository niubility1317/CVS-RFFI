"""Observe R88 and the prior frozen OSR on an arriving registration block, separately for each frontend."""
import os
from time import perf_counter
import numpy as np
from experiments.pamf_phase2_practical.io import require,read,write
from . import aligned_anchors as paired,aligned_oscillator as raw,prepared_osr as fast
from .r88_enrollment import nominate


def frontend_space(capsule,ref):
    return capsule+"|"+ref.space


def earlier_scores(previous,current,indices,space):
    if previous is None:
        require(indices is None and len(current.names)==6,"Expected initial enrollment")
        return None
    n=len(previous.names)
    require(previous.names==current.names[:n] and previous.ids==current.ids[:5*n] and
            previous.space==current.space,"Wrong prior enrollment")
    features=current.stages[-1][0].gate.bank[5*n:]
    short=current.fields[n:].reshape(-1,2,156)
    edge=current.ramps[n:].reshape(-1,2,120)
    fields=np.concatenate((short,edge),axis=2)
    require(len(features)==len(fields)==len(indices) and (indices>=0).all() and (indices<n).all(),
            "Mismatched incoming records")
    bank=fast.Prepared(previous,space=space)
    return np.asarray([bank.verify(q,d,bank.names[i],space=space)["margin"]
                      for q,d,i in zip(features,fields,indices,strict=True)])


def run(path,config,*,method,verifier,space,arms,fuse):
    import torch
    from experiments.pamf_phase2_practical.scalr_pilot import runtime
    from .aligned_predict import check_config
    from .predict import check,take
    c,rt,root=runtime(config)
    check_config(c)
    require(c["verifier"]==verifier and path=="osr" and c["score_ref"]==raw.SOURCE,"Wrong run")
    cap=root.parent/c["aligned_run"]/"open_capsule"
    check(read(cap/"manifest.json"),c)
    a,b,d=paired.sources(c,root)
    src=root.parent/raw.SOURCE/path
    meta=read(src/"complete.json")
    require(meta["module"]==raw.prev.SPACE and not meta["query_fit"] and not meta["truth_read"]
            and meta["model_seed"]==c["seed"] and all(meta[k]==c[k] for k in
            ("parent","recovery","recovery_run","scope","pagr_ref","dura_ref","dura_plane"))
            and [v["split"] for v in meta["records"]]==c["splits"],"Wrong score source")
    dst=root/path
    dst.mkdir()
    extract,probe,observe=paired.current.frontend(c,rt,raw_adapter=method.encode)
    banks=[method.Bank(),method.Bank()]
    refs=[None,None]
    rows=[]
    for n,sid in zip(c["stages"],c["splits"],strict=True):
        names,ids=banks[0].names,banks[0].ids
        with np.load(cap/(sid+".npz"),allow_pickle=False) as z:
            block,tx,iq=take(z,c,sid,len(names),n,ids)
        start=perf_counter()
        names+=tuple(tx)
        ids+=tuple(block)
        proposal=nominate(config,len(banks[0].names),n,names,ids)
        nomination_s=perf_counter()-start
        tic=perf_counter()
        observation=observe(iq)
        support_s=perf_counter()-tic
        state=f"state-{n}.npz"
        reports=[]
        for j,(prefix,provider,first,second,base_space) in enumerate((
            ("",paired.current.Bank,a/state,a/f"plane-{n}.npz",paired.INPUT),
            ("dura-",paired.historical.Bank,b/state,d/state,paired.parent.SPACE))):
            ref=provider.load(first,second)
            require(ref.names==names and ref.ids==ids,"Unmatched registered supports")
            label=frontend_space(c["capsule"],ref)
            tic=perf_counter()
            margins=earlier_scores(refs[j],ref,proposal,base_space)
            replay_s=perf_counter()-tic
            tic=perf_counter()
            stats=banks[j].register(observation,tx,block,space=label,proposals=proposal,prior=margins)
            fit_s=perf_counter()-tic+replay_s+support_s+nomination_s
            file=dst/(prefix+state)
            banks[j].save(file)
            tic=perf_counter()
            banks[j]=method.Bank.load(file,names,ids,space=label)
            load_s=perf_counter()-tic
            refs[j]=ref
            reports.append(dict(space=label,fit_s=fit_s,load_s=load_s,replay_s=replay_s,
               state_bytes=first.stat().st_size+second.stat().st_size+file.stat().st_size,
               incremental_state_bytes=file.stat().st_size,calibration=stats))
        gate=fast.Prepared(refs[0],space=paired.INPUT)
        times,added=[],[]
        for _ in range(6):
            tic=perf_counter()
            f,h=extract(probe)
            margin=gate.verify(f[0],h[0],names[0],space=paired.INPUT)["margin"]
            torch.cuda.synchronize()
            mid=perf_counter()
            banks[0].verify(observe(probe)[0],names[0],margin,space=reports[0]["space"])
            end=perf_counter()
            times.append((end-tic)*1000)
            added.append((end-mid)*1000)
        rows.append(dict(classes=n,split=sid,added=len(tx),support_feature_s=support_s,
                 nomination_s=nomination_s,b1_median_ms=float(np.median(times[1:])),
                 b1_p95_ms=float(np.quantile(times[1:],.95)),extra_ms=float(np.median(added[1:])),
                 historical=reports[1],**reports[0]))
        print("PAIR_FROZEN",n,reports[0]["fit_s"],reports[1]["fit_s"],flush=True)
    with np.load(cap/"query.npz",allow_pickle=False) as data:
        require(set(data.files)=={"ids","iq"} and data["iq"].shape==(1728,2,256),"Wrong query view")
        qid=data["ids"]
        require(len(set(qid))==len(qid)==1728 and not set(qid).intersection(ids),"Wrong query IDs")
        tic=perf_counter()
        x,err=method.measure(observe(data["iq"]))
        extract_s=perf_counter()-tic
    for row in rows:
        n=row["classes"]
        label=f"choices-{n}.npz"
        tic=perf_counter()
        controls=raw.unbound(src/label,qid,names[:n],row["split"])
        start=perf_counter()
        chosen=[]
        for control,prefix,info in zip(controls,("","dura-"),(row,row["historical"]),strict=True):
            bank=method.Bank.load(dst/f"{prefix}state-{n}.npz",names[:n],ids[:5*n],space=info["space"])
            chosen.append(fuse(control,method.scores(bank.model,x,err)))
        result=np.concatenate(chosen,axis=2)
        row.update(query_count=len(qid),source_read_s=start-tic,decision_s=perf_counter()-start)
        require(result.shape==(len(qid),n,len(arms)) and np.isfinite(result).all(),"Invalid blind evidence")
        with (dst/label).open("xb") as f:
            np.savez(f,ids=qid,names=names[:n],split=row["split"],arms=arms,space=space,scores=result)
        print("PAIR_CHOICES",n,row["decision_s"],flush=True)
    with (dst/"observations.npz").open("xb") as f:
        np.savez(f,ids=qid,x=x,error=err)
    write(dst/"complete.json",dict(module=space,path=path,records=rows,truth_read=False,query_fit=False,
          model_seed=c["seed"],parent=c["parent"],recovery=c["recovery"],scope=c["scope"],
          recovery_run=c["recovery_run"],pagr_ref=c["pagr_ref"],dura_ref=c["dura_ref"],dura_plane=c["dura_plane"],
          score_ref=raw.SOURCE,query_features_s=extract_s,modes=method.METHODS,clock_version=method.VERSION,
          gpu=os.environ["CUDA_VISIBLE_DEVICES"],peak_cuda_mib=torch.cuda.max_memory_reserved()/2**20))
