"""Retrospective scorer of completed rows, never a selector or prediction input."""
import sys
import json
import numpy as np
import bindings as b
from score import validate,load
from score_coordinate_seeds import HISTORY

GROUPS = [('RPG',4,'20261224-phase1-iq-repairguard-wisig-lora-m8-r01')]
BASE = "20261222-phase1-btf23-factor-wisig-lora-m48-r01"


def compare(side):
    sys.path.insert(0,str(b.SIM))
    from experiments.pamf_lora_main.data import TARGET
    groups = b.SPLITS if side=="wisig" else dict.fromkeys(TARGET,2000)
    parent = b.RUNS/BASE/side/"BTL1"
    old,ids = validate(parent,side,"BTL1",groups)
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
    if int(before[1:].sum())!={"wisig":159934,"lora":28442}[side]:
        raise ValueError("Changed reference")
    candidates = [old[:,:,1],old[:,:,0]]
    for key,folder in [('CGR7', '20261224-phase1-iq-cyclefield-wisig-lora-m16-r01'), ('RPA7', '20261224-phase1-iq-rampfield-wisig-lora-m16-r01'), ('RCF1', '20261224-phase1-iq-rxfilter-wisig-lora-m4-r01'), ('FMC1', '20261224-phase1-iq-foldmask-wisig-lora-m4-r01'), ('NBD1', '20261224-phase1-iq-noisebias-wisig-lora-m4-r02')]:
        path = b.RUNS/folder/side/key
        c,order = validate(path,side,key,groups)
        if not np.array_equal(old[:,:,0],c[:,:,0]) or any(not np.array_equal(ids[k],order[k]) for k in groups):
            raise ValueError('Different single-packet decision bank')
        candidates.append(c[:,:,1])
        expected = b.read(path/'metrics.json')['summary']
        assert (c[:,:,1]==truth).sum(-1).tolist()==[expected[v]['restored']['correct'] for v in b.VIEWS]
    bank = np.stack(candidates)
    cover = (bank==truth[None,None,:]).any(0)
    records = []
    for j,v in enumerate((*b.VIEWS,"six")):
        pick = slice(1,None) if v=="six" else slice(j,j+1)
        h = hits[:,pick,:]
        base = before[pick]

        for arm,new in zip(('RPG0','RPG1','RPG2','RPG3'),h,strict=True):
            r = raw[pick]
            gain,harm = new & ~base, ~new & base
            records.append(dict(side=side,view=v,arm=arm,n=int(base.size),base=int(base.sum()),
                    correct_possible=int(cover[pick].sum()),
                    fresh_only=int((new & ~cover[pick]).sum()),
                    outside=int((~(bank[:,pick,:]==preds[int(arm[-1])][pick][None]).any(0)).sum()),
                    new=int(new.sum()),raw_only=int((r & ~base).sum()),
                    raw_retained=int((gain & r).sum()),both_wrong_gained=int((gain & ~r).sum()),
                    both_right_lost=int((harm & r).sum()),parent_only_lost=int((harm & ~r).sum()),
                    net=int(gain.sum()-harm.sum())))
    return records


if __name__=="__main__":
    if sys.argv[1] not in b.SIDES:
        raise ValueError("Unknown dataset")
    print(json.dumps(compare(sys.argv[1])))
