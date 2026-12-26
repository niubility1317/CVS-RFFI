"""Retrospective event accounting. Run only after all three-reader scores exist."""
import os,sys,json
os.environ["CUDA_VISIBLE_DEVICES"]=""
import numpy as np
import gmr3_full as plan
import pagr_ablate_score as paper
from bindings import SPLITS,VIEWS,read,SIM


def events(side):
    if read(plan.ROOT/"finished.json")!=dict(tasks=20,rows=4):
        raise ValueError("Incomplete full matrix")
    sys.path.extend([str(SIM),str(SIM/"code")])
    from experiments.pamf_lora_main.data import TARGET
    groups=SPLITS if side=="wisig" else dict.fromkeys(TARGET,2000)
    ref,_,order=paper.frozen(plan.reference.ROOT/side/"main",side,"main",groups,plan.reference)
    current,_,ids=paper.frozen(plan.ROOT/side/"main",side,"main",groups,plan)
    # Full LoRa archives store 2,000 rows in the fixed native order per receiver.
    # Only the WiSig archives include explicit split ID vectors.
    if side=="wisig" and any(not np.array_equal(order[g],ids[g]) for g in groups):
        raise ValueError("PGT2 order mismatch")
    full,_,truth,meta=paper.checked_rows(side,"main",plan)
    if not np.array_equal(full[:,:,:,-2:],current):
        raise ValueError("Replayed predictions changed")
    modes=dict(raw=full[:,:,:,0],PGT2=ref[:,:,:,0],BTL1=full[:,:,:,-1],GMR3=full[:,:,:,-2])
    hits={k:p==truth[None,:,None] for k,p in modes.items()}
    populations={"cross_rx":np.ones(len(truth),bool)} if side=="lora" else {p:meta['split']==p for p in SPLITS}
    records=[]
    for pop,mask in populations.items():
        for i,v in enumerate((*VIEWS,"six")):
            ix=slice(1,None) if v=="six" else slice(i,i+1)
            for j,seed in enumerate(plan.SEEDS):
                raw,pg,bt,new=[hits[key][ix,mask,j] for key in modes]
                for label,a in (("raw",raw),("PGT2",pg),("BTL1",bt)):
                    records.append(dict(side=side,population=pop,view=v,seed=seed,base=label,n=a.size,
                        kept=int((a&new).sum()),fix=int((~a&new).sum()),harm=int((a&~new).sum()),
                        both_wrong=int((~a&~new).sum()),lost_repairs=int((~raw&a&~new).sum()),
                        lost_common=int((raw&a&~new).sum()),correct=int(new.sum()),
                        net=int(new.sum())-int(a.sum())))
    return records


print(json.dumps([v for s in plan.b.SIDES for v in events(s)]))
