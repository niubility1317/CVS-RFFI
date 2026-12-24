"""Post-freeze matched reader comparisons for the ECP factorial study."""
import sys
import json
import numpy as np
import bindings as b
from edge_completion_run import ROOT,q
from score_lcd6_shared import HISTORY,load,validate,compare


def evaluate(side):
    if b.read(ROOT/"finished.json")!=dict(tasks=20,rows=6):
        raise ValueError("Incomplete independent scores")
    sys.path.insert(0,str(b.SIM))
    from experiments.pamf_lora_main.data import TARGET
    groups = b.SPLITS if side=="wisig" else dict.fromkeys(TARGET,2000)
    data = {}
    from cross_equalizer_run import ROOT as XEQ_ROOT
    keys = ('XEQ3',*q.KEYS)
    for key in keys:
        dest = (XEQ_ROOT if key==keys[0] else ROOT)/side/key
        waves,ids = validate(dest,side,key,groups)
        if data:
            if (any(not np.array_equal(order[g],ids[g]) for g in groups)
                    or not np.array_equal(data[keys[0]][:,:,0],waves[:,:,0])):
                raise ValueError("Different native packet order or raw judgments")
        else:
            order = ids
        data[key] = waves
    _,labels,strata = load(ROOT/side/q.KEYS[0],side,q.KEYS[0],
                           HISTORY/"official-target.zip" if side=="lora" else None)
    rows = []
    for a,c,kind in ((1,0,"completion"),(3,2,"completion"),(2,0,"support"),(3,1,"support")):
        k,v = keys[a],keys[c]
        result = compare(data[k],data[v],labels,strata["rx"])
        for view,row in result.items():
            rows.append(dict(side=side,effect=kind,model=k,control=v,view=view,
              net=row["net"],corrected=row["fix"],damaged=row["harm"],changed=row["changed"],
              delta_pp=row["pp"],lo=row["ci95"][0],hi=row["ci95"][1],
              rx_increase=sum(x>0 for x in row["rx"].values()),rx_total=len(row["rx"])))
    return rows


if __name__=="__main__":
    print(json.dumps(sum((evaluate(s) for s in b.SIDES),[])))
