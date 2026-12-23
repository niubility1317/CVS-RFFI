"""Independent CPU truth-side evaluation of the frozen, full paired rows."""
import csv
import sys
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import pagr_ablate as a
from pagr_ablate import b, paper, ROOT, RUN, SEEDS, C, GROUPS, BASELINES, modes
import score

ARCHIVE=b.RUNS/"20261217-phase1-iq-path-replay-wisig-lora-m40-r80-independent-scoring"/"official-labels"/"official-target.zip"
SCENES=(*b.VIEWS,"six")
AB_PAIRS=(("A1","A0"),("A2","A1"),("A3","A2"),("A4","A3"),("A4b","A3"),
          ("A5","A4"),("A5","A4b"),("A6","A5"),("A7","A6"),("B1","A6"),
          ("B2","B1"),("B3","B1"),("A7","B1"),("A7","B2"),("A7","B3"),
          ("A7","B4"),("B4","A6"))


def write_csv(path,rows):
    with path.open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_csv(p):
    with p.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def frozen(folder,side,group,groups,plan=a):
    meta=b.read(folder/"complete.json")
    names=plan.modes(group)
    if (meta["run"],meta["side"],meta["group"],meta["truth_read"],tuple(meta["views"]),
        tuple(meta["seeds"]),tuple(meta["outputs"]),meta["reference"]) != (
        plan.RUN,side,group,False,b.VIEWS,SEEDS,names,BASELINES[side].name):
        raise ValueError("Wrong run, seed, or output contract")
    arrays,shift,ids=[],[],{}
    with np.load(folder/"predictions.npz",allow_pickle=False) as data:
        for cohort,n in groups.items():
            if side=="wisig":
                ids[cohort]=data[cohort+"__ids"]
            entries,signals=[],[]
            for v in b.VIEWS:
                key=cohort+"__"+v
                p=data[key]
                s=data[key+"__shift"]
                if p.shape!=(n,3,len(names)) or p.dtype!=np.uint8 or p.max()>=b.CLASSES[side]:
                    raise ValueError("Invalid prediction panel")
                if s.shape!=(n,4) or not np.isfinite(s).all():
                    raise ValueError("Incomplete response diagnostics")
                entries.append(p)
                signals.append(s)
            arrays.append(np.stack(entries))
            shift.append(np.stack(signals))
    return np.concatenate(arrays,axis=1),np.concatenate(shift,axis=1),ids


def checked_rows(side,group,plan=a):
    sys.path.extend([str(b.SIM),str(b.SIM/"code")])
    if side=="lora":
        from experiments.pamf_lora_main.data import TARGET
        groups=dict.fromkeys(TARGET,2000)
    else:
        groups=b.SPLITS
    new,shift,ids=frozen(plan.ROOT/side/group,side,group,groups,plan)
    baseline=[]
    for seed in SEEDS:
        source=BASELINES[side]/side/paper.name(seed)
        ref=b.read(source/"complete.json")
        if (ref["run"],ref["seed"],ref["restorer"])!=(BASELINES[side].name,seed,paper.BAG):
            raise ValueError("Wrong reference seed or restorer")
        p,original_ids=score.validate(source,side,paper.name(seed),groups)
        if any(not np.array_equal(original_ids[k],ids[k]) for k in ids):
            raise ValueError("Mismatch between new and reference physical IDs")
        baseline.append(p[:,:,:2].astype(np.uint8))
    # All three seeds and all seven views have been checked before connecting truth.
    arm=paper.name(SEEDS[0])
    _,labels,strata=score.load(BASELINES[side]/side/arm,side,arm,ARCHIVE if side=="lora" else None)
    if len(labels)!=new.shape[1] or set(labels.tolist())!=set(range(b.CLASSES[side])):
        raise ValueError("Wrong evaluation labels")
    return np.concatenate([np.stack(baseline,axis=2),new],axis=3),shift,labels,strata


def contrast(x,y):
    return int(np.count_nonzero(x & ~y)),int(np.count_nonzero(y & ~x))


def group_summary(rows):
    summary=[]
    keys=list(dict.fromkeys((x["population"],x["view"],x["output"]) for x in rows))
    for pop,view,key in keys:
        group=[x for x in rows if (x["population"],x["view"],x["output"])==(pop,view,key)]
        if [r["seed"] for r in group]!=list(SEEDS):
            raise ValueError("Missing paired seed")
        row=dict(population=pop,view=view,output=key,n_per_seed=group[0]["n"])
        for tag in ("acc","macro_f1","delta_pp","fix","harm","net"):
            values=[r[tag] for r in group]
            row[tag]=mean(values)
            row[tag+"_sd"]=stdev(values)
        summary.append(row)
    return summary


def evaluate(side,group,plan=a):
    if plan is a:
        folder=ROOT/side/group
        block,shift,labels,strata=checked_rows(side,group)
        names=("A0","A7",*modes(group))
        base,mix=(1.,1.,1.4,1.4),.5
    else:
        folder=plan.ROOT/side/group
        block,shift,labels,strata=checked_rows(side,group,plan)
        names=(*plan.REFS,*plan.modes(group))
        base,mix=plan.GAINS,plan.MIX
    truth=labels[None,:,None,None]
    hit=block==truth
    rows,subgroups,signals=[],[],[]
    populations={"cross_rx":np.ones(len(labels),dtype=bool)} if side=="lora" else {
        g:strata["split"]==g for g in b.SPLITS}
    for pop,mask in populations.items():
        selections=[(axis,value,np.flatnonzero(values[mask]==value))
                    for axis,values in {**strata,"tx":labels}.items() if axis!="split"
                    for value in np.unique(values[mask])]
        for iv,view in enumerate(b.VIEWS):
            s=shift[iv,mask]
            gains=np.array(base)+mix*np.clip(s,-.6,.6)
            for j in range(4):
                x=gains[:,j]
                signals.append(dict(population=pop,view=view,direction=j+1,mean=float(x.mean()),
                     sd=float(x.std()),p25=float(np.percentile(x,25)),median=float(np.median(x)),
                     p75=float(np.percentile(x,75)),clip_fraction=float(np.mean(abs(s[:,j])>=.6))))
        for si,seed in enumerate(SEEDS):
            for iv,view in enumerate(SCENES):
                which=slice(1,None) if view=="six" else slice(iv,iv+1)
                data=block[which,:,si,:][:,mask,:]
                targets=labels[mask]
                y=np.broadcast_to(targets,data.shape[:2]).ravel()
                current=hit[which,:,si,:][:,mask,:]
                for j,key in enumerate(names):
                    h=current[:,:,j]
                    fix,harm=contrast(h,current[:,:,0])
                    k=b.CLASSES[side]
                    pred=data[:,:,j].ravel()
                    cm=np.bincount(k*y.astype(np.int64)+pred,minlength=k*k).reshape(k,k)
                    f1=float(np.mean(2*cm.diagonal()/np.maximum(cm.sum(0)+cm.sum(1),1))*100)
                    if view=="six":
                        f1=mean(r["macro_f1"] for r in rows if r["population"]==pop
                                and r["seed"]==seed and r["view"] in b.VIEWS[1:] and r["output"]==key)
                    rows.append(dict(population=pop,seed=seed,view=view,output=key,n=h.size,
                        correct=int(h.sum()),acc=100*float(h.mean()),macro_f1=f1,fix=fix,harm=harm,
                        net=fix-harm,delta_pp=100*(fix-harm)/h.size))
                    for axis,value,chosen in selections:
                        sub=h[:,chosen]
                        good,bad=contrast(sub,current[:,chosen,0])
                        subgroups.append(dict(population=pop,seed=seed,view=view,output=key,
                                 axis=axis,level=str(value),n=sub.size,correct=int(sub.sum()),
                                 acc=100*float(sub.mean()),fix=good,harm=bad))
    write_csv(folder/"per_seed.csv",rows)
    write_csv(folder/"subgroups.csv",subgroups)
    write_csv(folder/"gains.csv",signals)
    write_csv(folder/"summary.csv",group_summary(rows))
    # Stored only on the independent truth side. Used for between-arm paired counts.
    with (folder/"score_pairs.npz").open("xb") as f:
        np.savez_compressed(f,hits=np.packbits(hit,axis=1),rx=strata["rx"],
                           **{"mask_"+k:v for k,v in populations.items()})
    b.save(folder/"scored.json",dict(status="ANALYZED",run=plan.RUN,side=side,group=group,
           seeds=SEEDS,views=b.VIEWS,outputs=names,truth_last=True))
    print("SCORED_COMPLETE",side,group,len(rows),flush=True)


def contrasts():
    pairs=list(AB_PAIRS)
    for group in C:
        pairs.extend([(group+"_adaptive",group+"_fixed"),(group+"_fixed",group+"_unit")])
        for suffix,base in (("unit","A5"),("fixed","A6"),("adaptive","A7")):
            me=group+"_"+suffix
            pairs.append((me,base) if group=="C0" else ("C0_"+suffix,me))
    return pairs


def finish(side,plan=a):
    root=(ROOT if plan is a else plan.ROOT)/side
    groups=GROUPS if plan is a else plan.GROUPS[side]
    refs=("A0","A7") if plan is a else plan.REFS
    pairs=contrasts() if plan is a else plan.pairs(side)
    rows,duels,signals,costs=[],[],[],[]
    hits={}
    for group in groups:
        d=root/group
        meta=b.read(d/"scored.json")
        if (meta["run"],meta["side"],meta["group"],meta["truth_last"])!=(plan.RUN,side,group,True):
            raise ValueError("Not a completed score")
        rows.extend(r for r in read_csv(d/"summary.csv") if group==groups[0] or r["output"] not in refs)
        if plan is a or group==groups[0]:
            signals.extend(dict(group=group,**r) for r in read_csv(d/"gains.csv"))
            cost=b.read(d/"cost.json")
            costs.append(dict(group=group,parameters=cost["parameters"],state_bytes=cost["state_bytes"],
                  macs=cost["module_MACs"],gpu=cost["gpu"],peak_MiB=cost["peak_MiB"],
                  g_ms=cost["g_ms"][0],g_p95_ms=cost["g_ms"][1],
                  gf_ms=cost["gf_ms"][0],gf_p95_ms=cost["gf_ms"][1]))
        with np.load(d/"score_pairs.npz",allow_pickle=False) as data:
            if group==groups[0]:
                rx=data["rx"]
                masks={k[5:]:data[k] for k in data.files if k.startswith("mask_")}
            elif not np.array_equal(rx,data["rx"]):
                raise ValueError("Inconsistent receiver ordering")
            matrix=np.unpackbits(data["hits"],axis=1,count=len(rx)).astype(bool)
            for j,k in enumerate(meta["outputs"]):
                if k in hits:
                    if not np.array_equal(hits[k],matrix[:,:,:,j]):
                        raise ValueError("Incompatible reference predictions")
                else:
                    hits[k]=matrix[:,:,:,j].copy()
    for pop,mask in masks.items():
        rxm=rx[mask]
        levels,codes=np.unique(rxm,return_inverse=True)
        idx=np.random.default_rng(20261223).integers(len(levels),size=(2000,len(levels)))
        denom=np.bincount(codes)
        for left,right in pairs:
            x,y=hits[left][:,mask],hits[right][:,mask]
            for iv,v in enumerate(SCENES):
                sel=slice(1,None) if v=="six" else slice(iv,iv+1)
                a1,a2=x[sel],y[sel]
                good,bad=contrast(a1,a2)
                diff=a1.astype(np.int8)-a2
                seed_delta=diff.mean((0,1))*100
                by_rx=np.bincount(codes,weights=diff.mean((0,2)))
                boot=100*by_rx[idx].sum(1)/denom[idx].sum(1)
                lo,hi=np.percentile(boot,[2.5,97.5])
                duels.append(dict(population=pop,view=v,left=left,right=right,
                     delta_pp=float(seed_delta.mean()),seed_sd=float(seed_delta.std(ddof=1)),
                     fixes_3_seeds=good,harms_3_seeds=bad,net_3_seeds=good-bad,
                     rx_positive=int((by_rx>0).sum()),rx_total=len(levels),rx_lo=lo,rx_hi=hi))
    write_csv(root/"contrasts.csv",duels)
    write_csv(root/"summary.csv",rows)
    write_csv(root/"gain_distribution.csv",signals)
    write_csv(root/"costs.csv",costs)
    title="paired ablations" if plan is a else "PGT2 full paired evaluation"
    lines=["# "+side+" "+title,"","Fixed exposed benchmark. Mean and sample SD across three reader seeds.",
           "Descriptive intervals resample complete receivers. Gains are percentage points.",
           "Compute time is measured under shared GPU load. The first cost row measures the deployed model.",
           "","| Population | Output | Clean % | Six % | Six macro-F1 % | U-L % |",
           "|---|---|---:|---:|---:|---:|"]
    for r in rows:
        if r["view"]!="six":
            continue
        same={t["view"]:t for t in rows if t["population"]==r["population"] and t["output"]==r["output"]}
        def fmt(t,k):
            return f"{float(t[k]):.3f} ± {float(t[k+'_sd']):.3f}"
        lines.append("| "+" | ".join([r["population"],r["output"],fmt(same["clean"],"acc"),
            fmt(r,"acc"),fmt(r,"macro_f1"),fmt(same[b.VIEWS[-1]],"acc")])+" |")
    lines.extend(["","| Primary six-condition comparison | Change | Receiver interval |","|---|---:|---:|"])
    for r in duels:
        if r["population"]=="cross_rx" and r["view"]=="six":
            lines.append(f'| {r["left"]} − {r["right"]} | {r["delta_pp"]:+.4f} | [{r["rx_lo"]:.4f}, {r["rx_hi"]:.4f}] |')
    (root/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print("ANALYZED",side,len(rows),len(duels),flush=True)


if __name__=="__main__":
    side,group=sys.argv[1:]
    if side not in b.SIDES:
        raise ValueError(side)
    if group=="summary":
        finish(side)
    else:
        evaluate(side,group)
