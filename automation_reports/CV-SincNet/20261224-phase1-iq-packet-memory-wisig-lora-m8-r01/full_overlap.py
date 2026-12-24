"""Post-score union of previously frozen, independently scored full populations."""
import sys
import json
import numpy as np
import csp_full as plan
import pagr_ablate_score as paper
from bindings import SPLITS, SIM, VIEWS, read


def count(side):
    if read(plan.ROOT/"finished.json")!=dict(tasks=20,rows=4) or not (plan.ROOT/side/"main"/"scored.json").is_file():
        raise ValueError("Full cohort incomplete")
    if side=="lora":
        sys.path.extend([str(SIM),str(SIM/"code")])
        from experiments.pamf_lora_main.data import TARGET
        groups = dict.fromkeys(TARGET,2000)
    else:
        groups = SPLITS
    ref = plan.reference
    current,_,ids = paper.frozen(plan.ROOT/side/"main",side,"main",groups,plan)
    historical,_,order = paper.frozen(ref.ROOT/side/"main",side,"main",groups,ref)
    # WiSig has explicit packet IDs. LoRa Full uses the complete frozen order
    # within each named 2,000-packet receiver block, validated above.
    if set(ids)!=set(order) or any(not np.array_equal(ids[g],order[g]) for g in ids):
        raise ValueError("Different physical order")
    if ref.modes("main")!=("PGT2",) or plan.modes("main")!=("CSP1","BTL1"):
        raise ValueError("Unexpected record columns")
    block,_,labels,strata = paper.checked_rows(side,"main",ref)
    if not np.array_equal(block[:,:,:,-1:],historical):
        raise ValueError("Different reference decisions")
    # Axes: condition, original packet, reader, pre-existing recovery output.
    wave = np.concatenate([historical,current[:,:,:,1:],current[:,:,:,:1],block[:,:,:,:1]],axis=3)
    splits = {"cross_rx":np.ones(len(labels),bool)} if side=="lora" else {
            s:strata["split"]==s for s in SPLITS}
    records = []
    for pop,mask in splits.items():
        hit = wave[:,mask]==labels[None,mask,None,None]
        for j,v in enumerate((*VIEWS,"six")):
            sample = hit[1:] if v=="six" else hit[j:j+1]
            n = int(np.prod(sample.shape[:-1]))
            record = dict(side=side,population=pop,view=v,n=n)
            for i,name in enumerate(["PGT2","BTL1","CSP1","raw"]):
                record[name] = int(sample[...,i].sum())
            for k,tag in ((2,"pair"),(3,"three"),(4,"with_raw")):
                # Shared decision: one waveform per condition and packet for all readers.
                # Relaxed: allow different waveforms for each reader as well.
                x = sample[...,:k]
                record[tag+"_shared"] = int(x.sum(axis=2).max(axis=-1).sum())
                record[tag+"_relaxed"] = int(x.any(axis=-1).sum())
            records.append(record)
    return records


if __name__=="__main__":
    print(json.dumps(count("wisig")+count("lora")))
