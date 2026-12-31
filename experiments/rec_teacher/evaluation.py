"""Frozen prediction first. Only the separate score process opens truth."""
import csv
import time

import numpy as np

from common import (FAST_LORA, BASE, RUN, ORIGINAL, SEEDS, VIEWS, CROP, REF, K, N, BATCHES,
                    reader_api, check, read, save)

GROUPS = {"cross_rx":126000,"cross_both":42000}


def wisig_clean(api):
    # Read only the original clean waveform and the positions from the two fixed cohorts.
    from experiments.cric_dura_comparison.evaluation import handle
    cfg = api.b.wisig_config("predict")
    all_ids = np.load(CROP/"ids.npy",allow_pickle=False)
    parts,keys = [],[]
    for group,n in GROUPS.items():
        manifest,ids,idx = handle(api.b.Path(cfg["tests"][group]["views_root"]),cfg["classes"])
        check(len(ids)==n and idx is not None,"bad WiSig split")
        x = np.load(manifest["clean_ref"],mmap_mode="r",allow_pickle=False)[idx]
        parts.append(x[:,0]+1j*x[:,1])
        keys.append(np.asarray(ids))
    check(np.array_equal(all_ids,np.concatenate(keys)),"different WiSig physical order")
    return np.concatenate(parts)


def observations(side,api):
    if side == "lora":
        for rx,view,x,_ in api.b.observed(side,panel=False):
            yield rx,view,x
        return
    cfg = read(CROP/"generated.json")
    check(cfg["crop"]==[24,280] and cfg["count"]==168000 and not cfg["truth_read"]
          and tuple(cfg["scenes"]) == VIEWS[1:], "unaligned WiSig")
    yield "main","clean",wisig_clean(api)
    for view in VIEWS[1:]:
        yield "main",view,np.load(CROP/(view+".npy"),mmap_mode="r",allow_pickle=False)


def batch_decisions(api,models,z,side):
    import torch
    check(torch.isfinite(z).all() and z.shape[1]==N[side],"invalid IQ")
    if FAST_LORA:
        from lora_fast import shared_decisions
        check(side=="lora" and tuple(m[0] for m in models)==SEEDS,"wrong shared readouts")
        return shared_decisions(api,models,z)
    return torch.stack([api.decide(model,enc(z),side) for _,model,enc in models],1).byte().cpu()


def predict(side,arm,folder):
    import torch
    from inherited import load_recovery, foundation
    api = reader_api(side)
    models = list(api.paper.readers(side))
    check(tuple(m[0] for m in models)==SEEDS,"wrong readouts")
    if arm=="PARENT":
        folder.mkdir()
        net=foundation(side,"cuda")
    else:
        freeze = read(folder/"frozen.json")
        cfg = freeze["source"]
        source_run = ORIGINAL if (folder/"reuse.json").is_file() else RUN
        check(freeze["step"]==6*BATCHES[side] and (cfg["arm"],cfg["side"],cfg["run"])==(arm,side,source_run)
              and read(folder/"validation.json")["arm"]==arm,"unfrozen teacher")
        net = load_recovery(folder/"teacher.pt",api,side,"cuda")
        check(net.side == side,"wrong model side")
    batch = 192 if side=="wisig" else 32
    outputs = {}
    start = time.perf_counter()
    total = 0
    with torch.no_grad():
        # Benchmark with source-free synthetic single packets.
        probe = torch.randn(1,N[side],device="cuda",dtype=torch.complex64)
        times = []
        for j in range(60):
            torch.cuda.synchronize()
            tic = time.perf_counter()
            net(probe)
            torch.cuda.synchronize()
            if j>=10:
                times.append((time.perf_counter()-tic)*1000)
        for group,view,x in observations(side,api):
            n = 168000 if side=="wisig" else 2000
            check(x.shape==(n,N[side]) and x.dtype==np.complex64,"wrong IQ shape")
            rows = []
            for j in range(0,n,batch):
                z = net(api.b.tensor(x[j:j+batch]))
                rows.append(batch_decisions(api,models,z,side))
                total += len(z)
                if j==0 or (j//batch)%128==0:
                    print("PREDICT",group,view,total,round(time.perf_counter()-start,2),
                          torch.cuda.max_memory_reserved()//2**20,flush=True)
            outputs[group+"__"+view] = np.from_dlpack(torch.cat(rows)).copy()
    expected = 1176000 if side=="wisig" else 210000
    check(total==expected and len(outputs)==(7 if side=="wisig" else 105),
          "incomplete population")
    if side=="wisig":
        outputs["ids"] = np.load(CROP/"ids.npy",allow_pickle=False)
    with (folder/"predictions.npz").open("xb") as file:
        np.savez(file,**outputs)
    save(folder/"predicted.json",dict(run=RUN,arm=arm,side=side,seeds=SEEDS,truth_read=False,
         packets=total,seconds=time.perf_counter()-start,peak_mib=torch.cuda.max_memory_reserved()//2**20,
         b1_median_ms=float(np.median(times)),b1_p95_ms=float(np.percentile(times,95))))


def fixed(folder,side,arm,groups,views,run_id=RUN):
    cfg = read(folder/"predicted.json")
    check((cfg["run"],cfg["side"],cfg["arm"],tuple(cfg["seeds"]),cfg["truth_read"]) ==
          (run_id,side,arm,SEEDS,False),"wrong predictions")
    with np.load(folder/"predictions.npz",allow_pickle=False) as f:
        if side=="wisig":
            check(np.array_equal(f["ids"],np.load(CROP/"ids.npy")),"prediction order")
        arrays = []
        for group,n in groups.items():
            part = np.stack([f[group+"__"+v] for v in views])
            check(part.shape==(len(views),n,3) and part.dtype==np.uint8
                  and part.max()<K[side],"invalid panel")
            arrays.append(part)
    return np.concatenate(arrays,axis=1)


def summarize(y,p,classes):
    cm = np.bincount(classes*y.astype(int)+p,minlength=classes**2).reshape(classes,classes)
    return 100*float(np.mean(y==p)),100*float(np.mean(2*cm.diagonal()/np.maximum(1,cm.sum(0)+cm.sum(1))))


def write_csv(path,rows):
    with path.open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def score(side,arm,folder):
    # Called only by a new CPU interpreter after all three seeds and seven views have closed.
    import sys
    from common import PAPER
    sys.path.insert(0,str(PAPER))
    import pgt2_paper as plan
    import pagr_ablate_score as sc
    if side=="lora":
        sys.path.extend([str(plan.b.SIM),str(plan.b.SIM/"code")])
        from experiments.pamf_lora_main.data import TARGET
        check(len(TARGET)==15,"wrong LoRa RX")
        groups=dict.fromkeys(TARGET,2000)
    else:
        groups={"main":168000}
    pred=fixed(folder,side,arm,groups,VIEWS)
    paired=fixed(BASE/side/"PARENT",side,"PARENT",groups,VIEWS)
    if side=="wisig":
        old=CROP.parent/"20261228-phase1-pagr-teacher-wisig-lora-m28-r02"/side/"E"
        check(read(old/"predicted.json")["run"]==old.parents[1].name,"E provenance")
        e=fixed(old,side,"E",groups,("clean",),old.parents[1].name)
        _,_,ids=sc.frozen(plan.ROOT/"wisig/main",side,"main",GROUPS,plan)
        check(np.array_equal(np.concatenate(list(ids.values())),np.load(CROP/"ids.npy")),"wrong baseline IDs")
        prior,direct=[],[]
        for view in VIEWS[1:]:
            with np.load(CROP/(view+".npz")) as a,np.load(REF/(view+".npz")) as b:
                direct.append(a["pred"][:,:,0])
                prior.append(b["pred"][:,:,0])
        ref=np.concatenate([e,np.stack(prior)])
        check(ref.shape==pred.shape and np.stack(direct).shape==pred[1:].shape,"WiSig references")
    history,_,y,strata=sc.checked_rows(side,"main",plan)
    if side=="wisig":
        raw=np.concatenate([history[:1,:,:,0],np.stack(direct)])
    else:
        raw,ref=history[:,:,:,0],history[:,:,:,2]
    check(raw.shape==ref.shape==pred.shape and len(y)==pred.shape[1],"unaligned outcomes")
    strata["tx"]=y
    rows,breakdowns=[],[]
    pops={"cross_rx":np.ones(len(y),bool)} if side=="lora" else {
        key:strata["split"]==key for key in GROUPS}
    for pop,mask in pops.items():
        check(mask.sum()==(30000 if side=="lora" else GROUPS[pop]),"wrong split")
        ty=y[mask]
        subsets=[(key,str(k),v[mask]==k) for key,v in strata.items() if key!="split" for k in np.unique(v[mask])]
        for i,view in enumerate(VIEWS):
            for j,seed in enumerate(SEEDS):
                a,b,c=[m[i,mask,j] for m in (raw,ref,pred)]
                hit,old,new=(a==ty),(b==ty),(c==ty)
                matched=paired[i,mask,j]
                same_solver=matched==ty
                acc,f1=summarize(ty,c,K[side])
                row=dict(pop=pop,view=view,seed=seed,n=len(ty),raw=100*hit.mean(),reference=100*old.mean(),
                         acc=acc,macro_f1=f1,fix=int((new&~hit).sum()),harm=int((~new&hit).sum()),
                         matched=100*same_solver.mean(),solver_flips=int((matched!=b).sum()),
                         matched_fix=int((new&~same_solver).sum()),matched_harm=int((same_solver&~new).sum()),
                         parent_fix=int((new&~old).sum()),parent_harm=int((~new&old).sum()),
                         lost_reference_fixes=int((~hit&old&~new).sum()),net=int(new.sum())-int(hit.sum()))
                rows.append(row)
                for key,k,idx in subsets:
                    breakdowns.append(dict(pop=pop,view=view,seed=seed,axis=key,group=k,n=int(idx.sum()),
                        raw=100*hit[idx].mean(),reference=100*old[idx].mean(),acc=100*new[idx].mean(),
                        fix=int((new[idx]&~hit[idx]).sum()),harm=int((~new[idx]&hit[idx]).sum())))
    write_csv(folder/"paired.csv",rows)
    write_csv(folder/"strata.csv",breakdowns)
    result={}
    for pop in pops:
        vals=[np.mean([r["acc"] for r in rows if r["pop"]==pop and r["seed"]==s and r["view"]!="clean"])
              for s in SEEDS]
        result[pop]=dict(six=float(np.mean(vals)),sd=float(np.std(vals,ddof=1)),per_seed=vals)
    save(folder/"scored.json",dict(run=RUN,side=side,arm=arm,metrics=result))
