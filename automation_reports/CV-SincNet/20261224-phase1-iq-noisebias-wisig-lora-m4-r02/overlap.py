"""Retrospective scorer of completed rows, never a selector or prediction input."""
import sys
import json
import numpy as np
import bindings as b
from score import validate,load
from score_coordinate_seeds import HISTORY

GROUPS = [
    ("CGR",8,"20261224-phase1-iq-cyclefield-wisig-lora-m16-r01"),
    ("RPA",8,"20261224-phase1-iq-rampfield-wisig-lora-m16-r01"),
    ("PNF",2,"20261224-phase1-iq-pairedfront-wisig-lora-m4-r01"),
    ("BVC",2,"20261224-phase1-iq-biasfront-wisig-lora-m4-r01"),
    ("LRC",2,"20261224-phase1-iq-localrisk-wisig-lora-m4-r01"),
    ('RCF',2,'20261224-phase1-iq-rxfilter-wisig-lora-m4-r01'),
    ('FMC',2,'20261224-phase1-iq-foldmask-wisig-lora-m4-r01'),
    ('NBD',2,'20261224-phase1-iq-noisebias-wisig-lora-m4-r02'),
]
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
    assert len(preds)==28
    _,truth,_ = load(parent,side,"BTL1",HISTORY/"official-target.zip" if side=="lora" else None)
    hits = np.stack(preds)==truth[None,None,:]
    if hits.sum(-1).tolist()!=counts:
        raise ValueError("Independent scores disagree with saved outputs")
    before = old[:,:,1]==truth
    raw = old[:,:,0]==truth
    if int(before[1:].sum())!={"wisig":159934,"lora":28442}[side]:
        raise ValueError("Changed reference")
    records = []
    for j,v in enumerate((*b.VIEWS,"six")):
        pick = slice(1,None) if v=="six" else slice(j,j+1)
        h = hits[:,pick,:]
        base = before[pick]
        cover = h.any(0)
        union = cover|base
        ceiling = union|raw[pick]
        prev = h[:22].any(0)|base
        new_only = union & ~prev
        gain = cover & ~base
        common = ~union
        minimum = (85*base.size+99)//100
        records.append(dict(side=side,view=v,n=int(base.size),base=int(base.sum()),any_new=int(cover.sum()),
           prior_union=int(prev.sum()),new_only=int(new_only.sum()),
           new_even_with_raw=int((new_only & ~raw[pick]).sum()),
           new_even_with_raw_consensus=int((new_only & ~raw[pick] & (h[-6:].sum(0)>1)).sum()),
           plus_base=int(union.sum()),plus_raw=int(ceiling.sum()),repairable=int(gain.sum()),
           needed=int(minimum-base.sum()),one_only=int((gain & (h.sum(0)==1)).sum()),
           common_wrong=int(common.sum()),clean_raw_correct_common_wrong=int((common & raw[0]).sum()),
           any_new_pct=float(100*cover.mean()),with_base_pct=float(100*union.mean()),
           with_raw_pct=float(100*ceiling.mean())))
    return records


if __name__=="__main__":
    if sys.argv[1] not in b.SIDES:
        raise ValueError("Unknown dataset")
    print(json.dumps(compare(sys.argv[1])))
