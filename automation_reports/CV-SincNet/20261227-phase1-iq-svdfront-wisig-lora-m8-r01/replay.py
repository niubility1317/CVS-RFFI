"""After all rows have been independently scored, count transitions on the same packets."""
import os,sys,json
os.environ["CUDA_VISIBLE_DEVICES"]=""
import numpy as np
os.environ['REC_NOISE_STUDY']='PVS'
from noise_extrapolation_run import b,ROOT,q,dev
from score_lcd6_shared import HISTORY,validate,load


def compare(side):
    if b.read(ROOT/"finished.json") != dict(tasks=28,rows=8):
        raise ValueError("Incomplete development run")
    sys.path.insert(0,str(b.SIM))
    from experiments.pamf_lora_main.data import TARGET
    groups = b.SPLITS if side=="wisig" else dict.fromkeys(TARGET,2000)
    data = {}
    refs=dict(dev.BASES,BVC0=b.RUNS/"20261224-phase1-iq-biasfront-wisig-lora-m4-r01",PNF0=b.RUNS/"20261224-phase1-iq-pairedfront-wisig-lora-m4-r01")
    for k in (*refs,*q.KEYS):
        d = refs.get(k,ROOT)/side/k
        a,order = validate(d,side,k,groups)
        if not data:
            ids,raw = order,a[:,:,0]
        if not np.array_equal(raw,a[:,:,0]) or any(not np.array_equal(ids[g],order[g]) for g in groups):
            raise ValueError("Mismatched observed packets or raw decisions")
        data[k] = a[:,:,1]
    _,truth,strata = load(d,side,k,HISTORY/"official-target.zip" if side=="lora" else None)
    hit = {k:v==truth for k,v in data.items()}
    hit["raw"] = raw==truth
    rows = []
    def count(t):return int(t.sum())
    for i,k in enumerate(q.KEYS):
        metrics = b.read(ROOT/side/k/"metrics.json")["summary"]
        for j,v in enumerate((*b.VIEWS,"six")):
            part = slice(1,None) if v=="six" else slice(j,j+1)
            new = hit[k][part]
            if count(new)!=metrics[v]["restored"]["correct"]:
                raise ValueError("Conflicting frozen result")
            raw = hit["raw"][part]
            for ref in ["raw","PGT2","BTL1","PNF0","BVC0"]+(["PVS0"] if i in (1,2) else ["PVS1","PVS2"] if i==3 else []):
                old = hit[ref][part]
                gain, harm = ~old & new,old & ~new
                rows.append(dict(side=side,model=k,ref=ref,view=v,n=int(old.size),
                      kept=count(old & new),corrected=count(gain),harmed=count(harm),
                      still_wrong=count(~old & ~new),lost_repairs=count(harm & ~raw),
                      lost_common=count(harm & raw),new_both_wrong=count(gain & ~raw),
                      net=count(gain)-count(harm)))
    return rows


print(json.dumps([item for s in b.SIDES for item in compare(s)]))
