"""CPU-only paired comparison to DCR4 and this batch's parent after prediction freeze."""
import json
import sys
import numpy as np
import bindings as b
import dcr4_front_run as run
import dcr4_blocks_run as last
from score import load, validate
from score_coordinate_seeds import HISTORY
from score_lcf_prune import compare

sys.path.insert(0,str(b.SIM))
from experiments.pamf_lora_main.data import TARGET

PHASE = "edit"
PARENT = "ECA3"


def contrast(side):
    root=last.ROOT
    assert (root/"finished.json").is_file()
    groups=b.SPLITS if side=="wisig" else dict.fromkeys(TARGET,2000)
    archive=HISTORY/"official-target.zip" if side=="lora" else None
    old=run.parent_path(side,"DCR4")
    first,ids=validate(old,side,"DCR4",groups)
    _,truth,strata=load(old,side,"DCR4",archive)
    refs={"DCR4":first}
    if PARENT!="DCR4":
        prev,order=validate((run.ROOTS["edit"]/side/PARENT if PARENT in run.d.EDIT else run.parent_path(side,PARENT)),side,PARENT,groups)
        assert np.array_equal(prev[:,:,0],first[:,:,0]) and all(np.array_equal(order[t],ids[t]) for t in ids)
        refs[PARENT]=prev
    out={}
    for k in last.d.KEYS:
        a,order=validate(root/side/k,side,k,groups)
        assert np.array_equal(a[:,:,0],first[:,:,0]) and all(np.array_equal(order[t],ids[t]) for t in ids)
        out[k]={r:compare(a,y,truth,strata["rx"]) for r,y in refs.items()}
    return out


if __name__=="__main__":
    print(json.dumps({s:contrast(s) for s in b.SIDES},separators=(",",":")))
