"""Capture public, pre-merge R88 evidence, keeping the upstream winner frozen."""
import os
import sys
from time import perf_counter
import numpy as np
from experiments.pamf_phase2_practical.io import read,write,require
from . import aligned_joint_endpoint as original, joint_endpoint_verifier as integration
from . import aligned_pagr as front,component_agreement_verifier as core

SPACE="aligned-component-agreement-v1"
BASIC=("locked_clipped","locked_history_paired","locked_history_guarded")
COLUMNS=BASIC+tuple("locked_vote_"+k for k in core.RULES)+core.RAW
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_vote_coupled"


def observe(api,proposer,mapped):
    banks=tuple(zip(proposer.waves,proposer.policies,proposer.corrections,strict=True))
    states=tuple(zip(banks,proposer.frontiers,strict=True))
    diagnostics=[]
    result,near,raw,_,dist,native=api.renew.infer(proposer.methods,states,mapped,
                           only="neighbor",primary="neighbor",diagnostics=diagnostics)
    d=diagnostics[0]
    keys=api.renew.NEIGHBOR_DISTANCES
    table=np.stack((raw,-near,-native,-dist[-1],-d[keys.index("joint_neighbor")],-d[keys.index("simplex")]),axis=2)
    return result["neighbor"],table


def single(measurement):
    return np.column_stack((measurement["raw_scores"],-measurement["local_distances"],
               -measurement["native_distances"],-measurement["prototype_distances"],
               -measurement["neighbor_distances"],-measurement["simplex_distances"]))


def fused(table,q,now,algorithm=core):
    result=[]
    for pre in ("","dura_"):
        subset=table[:,:,[original.ARMS.index(pre+k) for k in BASIC]]
        result.extend((subset,algorithm.fuse(subset[:,:,1],q,now)))
    return np.concatenate(result,axis=2)


def run(path,config,*,algorithm=core,verifier="aligned_component_agreement",arms=ARMS,space=SPACE):
    import torch
    from experiments.pamf_phase2_practical.scalr_pilot import runtime
    from .aligned_predict import check_config
    from .predict import check,take
    c,rt,root=runtime(config)
    check_config(c)
    require(path=="osr" and c["verifier"]==verifier and c["endpoint_ref"]==integration.REFERENCE,
            "Wrong endpoint run")
    cap=root.parent/c["aligned_run"]/"open_capsule"
    check(read(cap/"manifest.json"),c)
    parent=root.parent/c["endpoint_ref"]/"osr"
    source=root.parent/c["classifier_ref"]/"practical"
    ref=read(parent/"complete.json")
    old=read(source/"complete.json")
    require(ref["module"]==original.previous.SPACE and old["module"]=="R88/neighbor" and old["input_path"]=="S0Q0"
            and all(ref[k]==c[k] for k in ("recovery","recovery_run","scope","parent","pagr_ref","dura_ref","score_ref"))
            and all(t["model_seed"]==c["seed"] and t["parent"]==c["parent"] and not t["query_fit"]
                    and not t["truth_read"] and [v["split"] for v in t["records"]]==c["splits"]
                    for t in (ref,old)),"Wrong upstream states")
    api=integration.published(rt["project"],c)
    shared,probe,separate=front.frontend(c,rt,share_raw=True,with_proposal=True)
    from .orbit_replay import ENGINE,compare
    require(c.get("orbit_runtime")==ENGINE,"Expected R237 replay")
    for size in (1,64):
        probe_input=np.random.default_rng(238+size).normal(size=(size,2,256)).astype(np.float32)
        compare(separate(probe_input),shared(probe_input))
    _,_,_,check_features=shared(probe)
    print("COMPONENT_SMOKE_PASS",flush=True)
    osr,proposal=root/"osr",root/"practical"
    osr.mkdir()
    proposal.mkdir()
    names=ids=()
    stages,rows,episodes=[],[],[]
    for n,sid in zip(c["stages"],c["splits"],strict=True):
        with np.load(cap/(sid+".npz"),allow_pickle=False) as z:
            added,tx,iq=take(z,c,sid,len(names),n,ids)
        names+=tuple(tx)
        ids+=tuple(added)
        start=perf_counter()
        system=integration.assemble(c,root,n,api,shared)
        require(system.names==names and system.ids==ids,"Wrong registration")
        load_s=perf_counter()-start
        score,test=observe(api,system.proposer,check_features)
        sample=system.proposer.predict_one(check_features)
        require(np.allclose(test[0],single(sample),atol=2.e-6,rtol=1.e-6) and
                np.allclose(score[0],sample["scores"]) and
                system.names[int(api._decisions(score,system.names)[0][0])]==sample["winner"],
                "R88 public measurement mismatch")
        tic=perf_counter()
        prior=algorithm.normalizer(episodes)
        diagnostics=None
        if stages:
            before=stages[-1][0]
            _,_,_,support=separate(iq)
            old_scores,trial=observe(api,before.proposer,support)
            if verifier in ("aligned_group_risk","aligned_group_transport","aligned_delayed_group"):
                old_winner=api._decisions(old_scores,before.names)[0]
                obs=algorithm.arrival(trial,old_winner)
            else:
                obs=algorithm.evidence(trial)[0]
            diagnostics=algorithm.describe(obs,prior) if algorithm is not core else dict(
                count=len(obs),mean=np.exp(obs).mean(0).tolist(),
                             predicted=np.exp(obs-prior).mean(0).tolist())
            episodes.append(obs)
        bias=algorithm.normalizer(episodes)
        file=osr/f"state-{n}.npz"
        with file.open("xb") as target:
            np.savez(target,space=space,split=sid,names=names,ids=ids,version=algorithm.VERSION,bias=bias)
        with np.load(file,allow_pickle=False) as z:
            require(tuple(z["names"])==names and tuple(z["ids"])==ids and str(z["split"])==sid and
                    str(z["version"])==algorithm.VERSION and str(z["space"])==space and
                    np.array_equal(z["bias"],bias),"State reload")
            bias=z["bias"]
        fit=perf_counter()-tic
        latency=[]
        result=None
        for i in range(9):
            tic=perf_counter()
            result=algorithm.verify_one(.1,test[0],bias,name=names[-1],names=names,registered_at=n)
            if i:latency.append((perf_counter()-tic)*1.e3)
        stages.append((system,bias))
        rows.append(dict(classes=n,split=sid,added=len(tx),load_s=load_s,fit_s=fit,state_bytes=file.stat().st_size,
                         b1_median_ms=float(np.median(latency)),b1_p95_ms=float(np.percentile(latency,95)),
                         bias=bias.tolist() if algorithm is core else len(bias),
                         prior=prior.tolist() if algorithm is core else len(prior),arrival=diagnostics))
        print("AGREEMENT_FROZEN",n,fit,bias.shape,flush=True)
    with np.load(cap/"query.npz",allow_pickle=False) as z:
        require(set(z.files)=={"ids","iq"} and z["iq"].shape==(1728,2,256),"Wrong blind observations")
        qid=z["ids"]
        require(len(set(qid))==len(qid)==1728 and not set(qid).intersection(ids),"Overlapping ID")
        tic=perf_counter()
        _,_,_,mapped=shared(z["iq"])
        feature_s=perf_counter()-tic
    proposals=[]
    history=None
    for row,(system,bias) in zip(rows,stages,strict=True):
        n,sid=row["classes"],row["split"]
        tic=perf_counter()
        predictions,parts=[],[]
        for j in range(0,len(qid),rt["decision_batch"]):
            u=api.subset(mapped,slice(j,j+rt["decision_batch"]))
            logits,table=observe(api,system.proposer,u)
            predictions.append(api._decisions(logits,system.names)[0])
            parts.append(table)
        y=np.concatenate(predictions)
        measurements=np.concatenate(parts)
        proposal_s=perf_counter()-tic
        label=f"pred-{n}.npz"
        with (proposal/label).open("xb") as output:
            np.savez(output,ids=qid,names=system.names,split=sid,y=y,arm="neighbor")
        with np.load(source/label,allow_pickle=False) as match:
            require(np.array_equal(qid,match["ids"]) and tuple(match["names"])==system.names
                    and str(match["arm"])=="neighbor" and str(match["split"])==sid and np.array_equal(y,match["y"]),
                    "R88 winner changed")
        proposals.append(dict(classes=n,split=sid,added=row["added"],query_count=len(qid),
                               decision_s=proposal_s,changed=0))
        tic=perf_counter()
        history,now=algorithm.step(measurements,bias,history)
        blind=f"choices-{n}.npz"
        controls=original.frozen_controls(parent/blind,system.names,qid,sid)
        out=fused(controls,history,now,algorithm)
        require(out.shape==(len(qid),n,len(arms)) and np.isfinite(out).all(),"Invalid agreement")
        row.update(query_count=len(qid),decision_s=perf_counter()-tic)
        with (osr/blind).open("xb") as f:
            np.savez(f,ids=qid,names=system.names,arms=arms,split=sid,space=space,scores=out)
        print("AGREEMENT_CHOICES",n,proposal_s,row["decision_s"],flush=True)
    common=dict(model_seed=c["seed"],parent=c["parent"],truth_read=False,query_fit=False,
                gpu=os.environ["CUDA_VISIBLE_DEVICES"])
    write(proposal/"complete.json",dict(**common,path="practical",module="R88/neighbor",input_path="S0Q0",
          records=proposals,release=integration.PUBLISHED,registration_ref=c["classifier_ref"]))
    write(osr/"complete.json",dict(**common,module=space,path=path,records=rows,recovery=c["recovery"],
          scope=c["scope"],recovery_run=c["recovery_run"],endpoint_ref=c["endpoint_ref"],
          query_features_s=feature_s,modes=algorithm.RULES,peak_cuda_mib=torch.cuda.max_memory_reserved()/2**20))


if __name__=="__main__":
    run(*sys.argv[1:])
