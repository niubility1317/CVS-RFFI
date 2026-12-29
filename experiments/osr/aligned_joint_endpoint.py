"""Recompute R88 proposals and OSR scores using a common raw PAMF pass, without any truth access."""
import os
import sys
from time import perf_counter
import numpy as np
from experiments.pamf_phase2_practical.io import read,write,require
from . import joint_endpoint_verifier as integration,aligned_shared_readout as previous
from . import aligned_pagr as front
from .aligned_prepared import latency

SPACE="aligned-r88-osr-single-packet-v1"
ARMS=previous.ARMS
PRIMARY=previous.PRIMARY
RULES=previous.single.RULES


def bench(system,probe,independent,api,*,replay=False):
    import torch
    before,after,front_ms,proposal,decision=[],[],[],[],[]
    n=len(system.names)
    for i in range(1+(8 if n==26 else 4)):
        for shared in ((True,False) if i%2 else (False,True)):
            torch.cuda.synchronize()
            t=perf_counter()
            if replay and not shared:
                f,h,x,separate=independent(probe)
                features=separate
            elif not shared:
                f,h,x,_=system.readout(probe)
                separate=independent(probe)
                features=separate
            else:
                f,h,x,mapped=system.readout(probe)
                features=mapped
            torch.cuda.synchronize()
            mid=perf_counter()
            candidate=system.name(features)
            end=perf_counter()
            result=system.osr.verify_readout(f,h,x,candidate,space=system.space)
            torch.cuda.synchronize()
            finish=perf_counter()
            if shared:
                now=result
                if i:
                    after.append((finish-t)*1000.)
                    front_ms.append((mid-t)*1000.)
                    proposal.append((end-mid)*1000.)
                    decision.append((finish-end)*1000.)
            else:
                old=result
                if i:
                    before.append((finish-t)*1000.)
        require(now["candidate"]==old["candidate"] and now["output"]==old["output"]
                and abs(now["margin"]-old["margin"])<1.e-7,"One-packet paths differ")
    for k in mapped:
        require(np.allclose(mapped[k],separate[k],rtol=1.e-6,atol=1.e-7),"Shared R88 feature mismatch")
    predicted=system.predict_one(probe[0])
    score=api.band_scores(system.proposer,mapped)["neighbor"]
    actual=api._decisions(score,system.names)[0]
    require(predicted["candidate"]==system.names[int(actual[0])]==now["candidate"] and
            abs(predicted["margin"]-now["margin"])<1.e-7,"R88 single and batch mismatch")
    return dict(before=latency(before),after=latency(after),front=latency(front_ms),
                proposal=latency(proposal),decision=latency(decision))


def frozen_controls(path,names,ids,sid):
    with np.load(path,allow_pickle=False) as z:
        require(set(z.files)=={"space","arms","names","ids","split","scores"} and str(z["space"])==previous.SPACE
                and tuple(z["names"])==names and str(z["split"])==sid and tuple(z["arms"])==ARMS and
                np.array_equal(z["ids"],ids),"Unexpected R220 control")
        scores=z["scores"]
    require(scores.shape==(len(ids),len(names),len(ARMS)) and np.isfinite(scores).all(),"Invalid score shape")
    return scores


def run(path,config):
    import torch
    from experiments.pamf_phase2_practical.scalr_pilot import runtime
    from .aligned_predict import check_config
    from .predict import check,take
    c,rt,root=runtime(config)
    check_config(c)
    require(path=="osr" and c["verifier"]=="aligned_joint_endpoint" and c["endpoint_ref"]==integration.REFERENCE,
            "Wrong endpoint run")
    cap=root.parent/c["aligned_run"]/"open_capsule"
    check(read(cap/"manifest.json"),c)
    parent=root.parent/c["endpoint_ref"]/"osr"
    source=root.parent/c["classifier_ref"]/"practical"
    ref=read(parent/"complete.json")
    old=read(source/"complete.json")
    require(ref["module"]==previous.SPACE and old["module"]=="R88/neighbor" and old["input_path"]=="S0Q0"
            and all(ref[k]==c[k] for k in ("recovery","recovery_run","scope","parent","pagr_ref","dura_ref","score_ref"))
            and all(t["model_seed"]==c["seed"] and t["parent"]==c["parent"] and not t["query_fit"]
                    and not t["truth_read"] and [v["split"] for v in t["records"]]==c["splits"]
                    for t in (ref,old)),"Wrong upstream states")
    api=integration.published(rt["project"],c)
    shared,probe,separate=front.frontend(c,rt,share_raw=True,with_proposal=True)
    replay="orbit_runtime" in c
    checks=[]
    if replay:
        from .orbit_replay import compare
        rng=np.random.default_rng(237)
        for size in (1,64):
            for j in range(2):
                synthetic=rng.normal(size=(size,2,256)).astype(np.float32)
                tic=perf_counter()
                fast=shared(synthetic)
                fast_s=perf_counter()-tic
                tic=perf_counter()
                plain=separate(synthetic)
                normal_s=perf_counter()-tic
                checks.append(dict(batch=size,warm=bool(j),fast_s=fast_s,normal_s=normal_s,
                                   error=compare(fast,plain)))
                print("ORBIT_REPLAY_PASS",checks[-1],flush=True)
    osr,proposal=root/"osr",root/"practical"
    osr.mkdir()
    proposal.mkdir()
    names=ids=()
    rows=[]
    stages=[]
    for n,sid,record in zip(c["stages"],c["splits"],ref["records"],strict=True):
        with np.load(cap/(sid+".npz"),allow_pickle=False) as z:
            added,tx,_=take(z,c,sid,len(names),n,ids)
        names+=tuple(tx)
        ids+=tuple(added)
        start=perf_counter()
        system=integration.assemble(c,root,n,api,shared)
        load_s=perf_counter()-start
        require(system.names==names and system.ids==ids,"Mismatched enrolled devices")
        times=bench(system,probe,separate,api,replay=replay)
        rows.append(dict(classes=n,split=sid,added=len(tx),load_s=load_s,fit_s=0.,
                   b1_median_ms=times["after"]["median_ms"],b1_p95_ms=times["after"]["p95_ms"],
                   state_bytes=record["state_bytes"],incremental_state_bytes=record["incremental_state_bytes"],
                   cache_bytes=record["cache_bytes"],**times))
        stages.append(system)
        print("INTEGRATED_FROZEN",n,times,flush=True)
    with np.load(cap/"query.npz",allow_pickle=False) as z:
        require(set(z.files)=={"ids","iq"} and z["iq"].shape==(1728,2,256),"Expected one observation")
        qid=z["ids"]
        require(len(set(qid))==len(qid)==1728 and not set(qid).intersection(ids),"Overlapping ID")
        tic=perf_counter()
        f,h,x,mapped=shared(z["iq"])
        feature_s=perf_counter()-tic
    proposals=[]
    for row,system in zip(rows,stages,strict=True):
        n,sid=row["classes"],row["split"]
        tic=perf_counter()
        predictions=[]
        for j in range(0,len(qid),rt["decision_batch"]):
            u=api.subset(mapped,slice(j,j+rt["decision_batch"]))
            z=api.band_scores(system.proposer,u)["neighbor"]
            predictions.append(api._decisions(z,system.names)[0])
        y=np.concatenate(predictions)
        proposal_s=perf_counter()-tic
        label=f"pred-{n}.npz"
        with (proposal/label).open("xb") as output:
            np.savez(output,ids=qid,names=system.names,split=sid,y=y,arm="neighbor")
        tic=perf_counter()
        table=np.concatenate([system.osr.block(f[j:j+64],h[j:j+64],x[j:j+64],space=front.INPUT)
                              for j in range(0,len(qid),64)])
        decision_s=perf_counter()-tic
        with np.load(source/label,allow_pickle=False) as match:
            require(np.array_equal(qid,match["ids"]) and tuple(match["names"])==system.names
                    and str(match["arm"])=="neighbor" and str(match["split"])==sid,"Wrong R126 proposals")
            changes=int((match["y"]!=y).sum())
        proposals.append(dict(classes=n,split=sid,added=row["added"],query_count=len(qid),
                               decision_s=proposal_s,changed=changes))
        blind=f"choices-{n}.npz"
        controls=frozen_controls(parent/blind,system.names,qid,sid)
        reference=controls[:,:,:len(RULES)]
        row.update(query_count=len(qid),comparisons=len(qid)*n,decision_s=decision_s,
                   changes=((table>=0)!=(reference>=0)).sum((0,1)).tolist(),
                   max_diff=abs(table-reference).max((0,1)).tolist(),proposal_changes=changes)
        with (osr/blind).open("xb") as output:
            np.savez(output,ids=qid,names=system.names,arms=ARMS,split=sid,space=SPACE,
                     scores=np.concatenate((table,controls[:,:,:len(RULES)],controls[:,:,2*len(RULES):]),axis=2))
        print("INTEGRATED_CHOICES",n,changes,row["max_diff"],row["changes"],flush=True)
    common=dict(model_seed=c["seed"],parent=c["parent"],truth_read=False,query_fit=False,
                gpu=os.environ["CUDA_VISIBLE_DEVICES"])
    write(proposal/"complete.json",dict(**common,path="practical",module="R88/neighbor",input_path="S0Q0",
          records=proposals,release=integration.PUBLISHED,registration_ref=c["classifier_ref"]))
    write(osr/"complete.json",dict(**common,module=SPACE,path=path,records=rows,recovery=c["recovery"],
          scope=c["scope"],recovery_run=c["recovery_run"],endpoint_ref=c["endpoint_ref"],
          query_features_s=feature_s,modes=RULES,peak_cuda_mib=torch.cuda.max_memory_reserved()/2**20,
          orbit_runtime=c.get("orbit_runtime","eager"),graph_comparisons=checks))


if __name__=="__main__":
    run(*sys.argv[1:])
