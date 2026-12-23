"""Independent three-reader comparison with the original PGT2 paper predictions."""
import sys
import numpy as np
import pagr_ablate_score as paper
from bindings import CLASSES, SPLITS, SIM, VIEWS, save


def paired(hit, control, rx):
    # Cluster resampling preserves pairing across all conditions, seeds and packets.
    diff = hit.astype(np.int8)-control.astype(np.int8)
    receivers = np.unique(rx)
    net = np.array([diff[:,rx==r].sum() for r in receivers])
    n = np.array([diff[:,rx==r].size for r in receivers])
    draws = np.random.default_rng(20261224).integers(len(n),size=(2000,len(n)))
    pp = 100*net[draws].sum(1)/n[draws].sum(1)
    lo,hi = np.percentile(pp,[2.5,97.5])
    return dict(fix=int((diff>0).sum()),harm=int((diff<0).sum()),net=int(diff.sum()),
                pp=float(100*diff.mean()),lo=float(lo),hi=float(hi),rx_up=int((net>0).sum()),
                rx_total=len(n))


def evaluate(plan,side):
    folder = plan.ROOT/side/plan.GROUP
    if side=="lora":
        sys.path.extend([str(SIM),str(SIM/"code")])
        from experiments.pamf_lora_main.data import TARGET
        groups = dict.fromkeys(TARGET,2000)
    else:
        groups = SPLITS
    current,_,ids = paper.frozen(folder,side,plan.GROUP,groups,plan)
    ref = plan.reference
    historical,_,order = paper.frozen(ref.ROOT/side/"main",side,"main",groups,ref)
    if ref.modes("main")!=("PGT2",) or any(not np.array_equal(ids[g],order[g]) for g in ids):
        raise ValueError("PGT2 and candidate IDs or view order differ")
    # Both exports are complete. Reuse the original paper mapping and reader checks.
    block,_,labels,strata = paper.checked_rows(side,"main",ref)
    if not np.array_equal(block[:,:,:,-1:],historical):
        raise ValueError("PGT2 reference column mismatch")
    outputs = {"PGT2":historical[:,:,:,0],plan.KEY:current[:,:,:,0]}
    if plan.PARENT!="PGT2":
        outputs[plan.PARENT] = current[:,:,:,1]
    elif not np.array_equal(current[:,:,:,1],outputs["PGT2"]):
        raise ValueError("PGT2 paired replay changed")
    pops = {"cross_rx":np.ones(len(labels),bool)} if side=="lora" else {
        s:strata["split"]==s for s in SPLITS}
    rows,changes,detail = [],[],[]
    for pop,mask in pops.items():
        y = labels[mask].astype(np.int64)
        preds = {k:t[:,mask] for k,t in outputs.items()}
        hits = {k:v==y[None,:,None] for k,v in preds.items()}
        axes = {k:v[mask] for k,v in strata.items() if k!="split"}
        axes["tx"] = y
        subsets = [(axis,str(name),np.flatnonzero(arr==name)) for axis,arr in axes.items()
                   for name in np.unique(arr)]
        for j,view in enumerate(paper.SCENES):
            ix = slice(1,None) if view=="six" else slice(j,j+1)
            for other in dict.fromkeys(("PGT2",plan.PARENT)):
                changes.append(dict(population=pop,view=view,baseline=other,
                  **paired(hits[plan.KEY][ix],hits[other][ix],axes["rx"])))
            for s,seed in enumerate(plan.SEEDS):
                for key,values in preds.items():
                    z = values[ix,:,s]
                    h = hits[key][ix,:,s]
                    correct = int(h.sum())
                    fix,harm = paper.contrast(h,hits["PGT2"][ix,:,s])
                    k = CLASSES[side]
                    scores = []
                    for v in z:
                        cm = np.bincount(k*y+v,minlength=k*k).reshape(k,k)
                        scores.append(100*np.mean(2*cm.diagonal()/np.maximum(cm.sum(0)+cm.sum(1),1)))
                    rows.append(dict(population=pop,seed=seed,view=view,output=key,n=h.size,
                                     correct=correct,acc=100*correct/h.size,macro_f1=float(np.mean(scores)),
                                     fix=fix,harm=harm,net=fix-harm,delta_pp=100*(fix-harm)/h.size))
                    for axis,value,chosen in subsets:
                        sub = h[:,chosen]
                        f,r = paper.contrast(sub,hits["PGT2"][ix,:,s][:,chosen])
                        detail.append(dict(population=pop,seed=seed,view=view,output=key,
                              axis=axis,value=value,n=sub.size,correct=int(sub.sum()),
                              acc=float(100*sub.mean()),fix=f,harm=r,net=f-r))
    for name,data in (("per_seed",rows),("subgroups",detail),("paired",changes),
                      ("summary",paper.group_summary(rows))):
        paper.write_csv(folder/(name+".csv"),data)
    save(folder/"scored.json",dict(run=plan.RUN,side=side,key=plan.KEY,rows=len(rows),
         reference=ref.RUN,outputs=list(outputs),seeds=plan.SEEDS,views=VIEWS,packets=len(labels)))
