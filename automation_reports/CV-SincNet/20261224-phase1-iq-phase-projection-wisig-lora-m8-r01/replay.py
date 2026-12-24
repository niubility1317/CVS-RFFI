"""Retrospective scorer of completed rows, never a selector or prediction input."""
import sys
import json
import numpy as np
import bindings as b
from score import validate,load
from score_coordinate_seeds import HISTORY

GROUPS = [('PHC',4,'20261224-phase1-iq-phase-projection-wisig-lora-m8-r01')]
BASE = "20261222-phase1-btf23-factor-wisig-lora-m48-r01"


def compare(side):
    sys.path.insert(0,str(b.SIM))
    from experiments.pamf_lora_main.data import TARGET
    groups = b.SPLITS if side=="wisig" else dict.fromkeys(TARGET,2000)
    parent = b.RUNS/BASE/side/"BTL1"
    old,ids = validate(parent,side,"BTL1",groups)
    fixed = {}
    for key,run in (("PGT2","20261223-phase1-pagr-lcf-gains-wisig-lora-m96-r01"),
                    ("CSP1","20261224-phase1-iq-conditionalchoice-wisig-lora-m4-r01")):
        folder = b.RUNS/run/side/key
        p,mapping = validate(folder,side,key,groups)
        if (not np.array_equal(p[:,:,0],old[:,:,0])
                or any(not np.array_equal(mapping[g],ids[g]) for g in groups)):
            raise ValueError("Control group, physical order or raw column changed")
        fixed[key] = (p[:,:,1],b.read(folder/"metrics.json")["summary"])
    preds,counts = [],[]
    for stem,n,run in GROUPS:
        root = b.RUNS/run
        if b.read(root/"finished.json")["rows"]!=2*n:
            raise ValueError("Incomplete two-sided trial")
        for j in range(n):
            key = stem+str(j)
            d = root/side/key
            candidate,order = validate(d,side,key,groups)
            if (not np.array_equal(old[:,:,0],candidate[:,:,0]) or
                    any(not np.array_equal(ids[k],order[k]) for k in groups)):
                raise ValueError("Different physical observations or raw column")
            preds.append(candidate[:,:,1].astype(np.int16))
            scores = b.read(d/"metrics.json")["summary"]
            counts.append([scores[v]["restored"]["correct"] for v in b.VIEWS])
    assert len(preds)==4
    _,truth,_ = load(parent,side,"BTL1",HISTORY/"official-target.zip" if side=="lora" else None)
    hits = np.stack(preds)==truth[None,None,:]
    if hits.sum(-1).tolist()!=counts:
        raise ValueError("Independent scores disagree with saved outputs")
    before = old[:,:,1]==truth
    raw = old[:,:,0]==truth
    controls = [before,raw]
    for pred,ref in fixed.values():
        correct = pred==truth
        if correct.sum(1).tolist()!=[ref[v]["restored"]["correct"] for v in b.VIEWS]:
            raise ValueError("Incorrect control decisions")
        controls.append(correct)
    union = np.stack(controls).any(0)
    unanimous = np.stack(controls).all(0)
    if int(before[1:].sum())!={"wisig":159934,"lora":28442}[side]:
        raise ValueError("Changed reference")
    records = []
    for j,v in enumerate((*b.VIEWS,"six")):
        pick = slice(1,None) if v=="six" else slice(j,j+1)
        h = hits[:,pick,:]
        base = before[pick]

        for arm,new in zip(('PHC0', 'PHC1', 'PHC2', 'PHC3'),h,strict=True):
            r = raw[pick]
            gain,harm = new & ~base, ~new & base
            records.append(dict(side=side,view=v,arm=arm,n=int(base.size),base=int(base.sum()),
                    new=int(new.sum()),raw_only=int((r & ~base).sum()),
                    raw_retained=int((gain & r).sum()),both_wrong_gained=int((gain & ~r).sum()),
                    both_right_lost=int((harm & r).sum()),parent_only_lost=int((harm & ~r).sum()),
                    net=int(gain.sum()-harm.sum()),all_wrong=int((~union[pick]).sum()),
                    all_right=int(unanimous[pick].sum()),new_coverage=int((new&~union[pick]).sum()),
                    lost_unanimous=int((~new&unanimous[pick]).sum())))
    return records


if __name__=="__main__":
    if sys.argv[1] not in b.SIDES:
        raise ValueError("Unknown dataset")
    print(json.dumps(compare(sys.argv[1])))
