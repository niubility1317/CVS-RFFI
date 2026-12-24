"""Retrospective scorer of completed rows, never a selector or prediction input."""
import sys
import json
import numpy as np
import bindings as b
from score import validate,load
from score_coordinate_seeds import HISTORY

GROUPS = [('CGR', 8, '20261224-phase1-iq-cyclefield-wisig-lora-m16-r01'), ('RPA', 8, '20261224-phase1-iq-rampfield-wisig-lora-m16-r01'), ('PNF', 2, '20261224-phase1-iq-pairedfront-wisig-lora-m4-r01'), ('BVC', 2, '20261224-phase1-iq-biasfront-wisig-lora-m4-r01'), ('LRC', 2, '20261224-phase1-iq-localrisk-wisig-lora-m4-r01'), ('RCF', 2, '20261224-phase1-iq-rxfilter-wisig-lora-m4-r01'), ('FMC', 2, '20261224-phase1-iq-foldmask-wisig-lora-m4-r01'), ('NBD', 2, '20261224-phase1-iq-noisebias-wisig-lora-m4-r02'), ('SPC', 2, '20261224-phase1-iq-packetchoice-wisig-lora-m4-r01'), ('CSP', 2, '20261224-phase1-iq-conditionalchoice-wisig-lora-m4-r01'), ('XEQ', 4, '20261224-phase1-iq-transfer-eq-wisig-lora-m8-r01'), ('ECP', 3, '20261224-phase1-iq-edge-completion-wisig-lora-m6-r01'), ('PMR', 4, '20261224-phase1-iq-packet-memory-wisig-lora-m8-r01'), ('RLM', 4, '20261224-phase1-iq-relational-wave-wisig-lora-m8-r01'), ('RXT', 4, '20261224-phase1-iq-reader-transfer-wisig-lora-m8-r01'), ('PHC', 4, '20261224-phase1-iq-phase-projection-wisig-lora-m8-r01'), ('ORC', 4, '20261224-phase1-iq-coherent-phase-wisig-lora-m8-r01'), ('NRV', 4, '20261224-phase1-iq-repeat-risk-wisig-lora-m8-r01'), ('APS', 4, '20261224-phase1-iq-antithetic-wisig-lora-m8-r01')]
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
    assert len(preds)==67
    _,truth,_ = load(parent,side,"BTL1",HISTORY/"official-target.zip" if side=="lora" else None)
    hits = np.stack(preds)==truth[None,None,:]
    if hits.sum(-1).tolist()!=counts:
        raise ValueError("Independent scores disagree with saved outputs")
    before = old[:,:,1]==truth
    raw = old[:,:,0]==truth
    if int(before[1:].sum())!={"wisig":159934,"lora":28442}[side]:
        raise ValueError("Changed reference")
    edges = np.cumsum([0]+[n for _,n,_ in GROUPS])
    assert edges.tolist()[-3:]==[59,63,67]
    per_family = np.stack([hits[a:b].any(0) for a,b in zip(edges[:-1],edges[1:])])
    records = []
    for j,v in enumerate((*b.VIEWS,"six")):
        pick = slice(1,None) if v=="six" else slice(j,j+1)
        good = before[pick]
        lost = ~good & before[0]
        count = per_family[:,pick].sum(0)
        available = hits[:,pick].sum(0)
        old = hits[:59,pick].any(0)
        a = hits[59:63,pick].any(0)
        c = hits[63:,pick].any(0)
        new = ~good & ~old & (a|c)
        if not np.array_equal((count>0),old|a|c):
            raise ValueError("Family sums differ from prediction union")
        records.append(dict(side=side,view=v,n=good.size,baseline=int(good.sum()),
            need=max(0,(85*good.size+99)//100-int(good.sum())),
            lost=int(lost.sum()),lost_uncovered=int((lost & (count==0)).sum()),
            unreachable=int((~good & (count==0)).sum()),
            still_wrong_with_raw=int((~good & ~raw[pick] & (count==0)).sum()),
            only_one_output=int((~good & (available==1)).sum()),
            bound59=int((good|old).sum()),new=int(new.sum()),new_even_with_raw=int((new&~raw[pick]).sum()),
            repeat_unique=int((new&a&~c).sum()),probes_unique=int((new&c&~a).sum()),
            both_families=int((new&a&c).sum()),recoverable_by_families=np.bincount(count[~good],minlength=20).tolist(),
            broken_by_outputs=np.bincount(67-available[good],minlength=68).tolist()))
    return records


if __name__=="__main__":
    print(json.dumps(compare(sys.argv[1])))
