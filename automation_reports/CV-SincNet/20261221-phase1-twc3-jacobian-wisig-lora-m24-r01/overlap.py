"""Aggregate shared errors of fixed students. No per-example predictions are selected."""
import json
import sys
import numpy as np
import bindings as b
import twc_jacobian_run as j
import twc_periodic_run as p
import dcr4_front_run as old
from score import validate, load
from score_coordinate_seeds import HISTORY

sys.path.insert(0,str(b.SIM))
from experiments.pamf_lora_main.data import TARGET


def run(side):
    for stage in (p,j):
        assert (stage.ROOT/"finished.json").is_file()
        assert all((stage.ROOT/side/k/"paired.json").is_file() for k in stage.q.KEYS)
    groups = b.SPLITS if side=="wisig" else dict.fromkeys(TARGET,2000)
    folder = old.parent_path(side,"DCR4")
    ref,ids = validate(folder,side,"DCR4",groups)
    archive = HISTORY/"official-target.zip" if side=="lora" else None
    _,truth,_ = load(folder,side,"DCR4",archive)
    def hit(root,k):
        a,packet = validate(root/side/k,side,k,groups)
        assert np.array_equal(ref[:,:,0],a[:,:,0])
        assert all(np.array_equal(ids[g],packet[g]) for g in ids)
        return a[:,:,1]==truth
    base = ref[:,:,1]==truth
    teacher = hit(p.coded.ROOT,"TWC3")
    banks = {key:np.stack([hit(stage.ROOT,k) for k in stage.q.KEYS])
             for key,stage in (("PWC",p),("JWC",j))}
    banks["combined"] = np.concatenate((banks["PWC"],banks["JWC"]))
    rows = []
    for name,votes in banks.items():
        success = votes.sum(0)
        for ix,scene in enumerate((*b.VIEWS,"six")):
            span = slice(1,None) if scene=="six" else slice(ix,ix+1)
            v,d,t = success[span],base[span],teacher[span]
            values = dict(side=side,group=name,view=scene,rows=len(votes),total=v.size,
                          dcr4_correct=int(d.sum()),all_correct=int((v==len(votes)).sum()),
                          mixed=int(((v>0)&(v<len(votes))).sum()),all_wrong=int((v==0).sum()),
                          dcr4_hit_all_miss=int((d&(v==0)).sum()),
                          teacher_hit_all_miss=int((t&(v==0)).sum()),
                          dcr4_miss_all_hit=int((~d&(v==len(votes))).sum()))
            assert values["all_correct"]+values["mixed"]+values["all_wrong"]==v.size
            rows.append(values)
    return rows


if __name__=="__main__":
    print(json.dumps([r for side in b.SIDES for r in run(side)]))
