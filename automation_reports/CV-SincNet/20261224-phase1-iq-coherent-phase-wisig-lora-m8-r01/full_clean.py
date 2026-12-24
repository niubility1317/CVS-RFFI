"""After scoring only: partition full frozen BTL1 errors by same-packet clean decisions."""
import json
import sys
import numpy as np
import csp_full as plan
import pagr_ablate_score as paper
from bindings import VIEWS, read


def count(side):
    base = plan.ROOT
    if (read(base/"finished.json")!=dict(tasks=20,rows=4)
            or not (base/side/"main"/"scored.json").is_file() or plan.modes("main")!=("CSP1","BTL1")):
        raise ValueError("Expected independently scored full CSP1 and BTL1 predictions")
    blocks,_,truth,strata = paper.checked_rows(side,"main",plan)
    selected = np.ones(len(truth),bool) if side=="lora" else strata["split"]=="cross_rx"
    z = blocks[..., -1][:,selected,:]
    assert z.shape==(7,int(selected.sum()),3)
    y = truth[selected][None,:,None]
    correct = z==y
    clean = correct[0]
    result = []
    for i,v in enumerate((*VIEWS,"six")):
        if v=="clean":
            continue
        expr = slice(1,None) if v=="six" else slice(i,i+1)
        c = correct[expr]
        stable = (z[expr]==z[:1])
        result.append(dict(side=side,view=v,n=c.size,restored=int(c.sum()),
                clean=int(clean.sum())*len(c),kept=int((c&clean).sum()),
                lost=int((~c&clean).sum()),recovered=int((c&~clean).sum()),
                wrong_both=int((~c&~clean).sum()),stable_wrong=int((~c&stable).sum())))
    return result


if __name__=="__main__":
    print(json.dumps(count("wisig")+count("lora")))
