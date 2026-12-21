"""Independent scoring. Each row must be complete before any truth-side load."""
import sys
import numpy as np
import bindings as b
from lcd6_shared_run import ARMS, ROOT, origin
from score import load, score, validate
from score_coordinate_seeds import HISTORY
from score_lcf_prune import compare


def run(side, key, folder=ROOT, arms=ARMS, controls=()):
    if side not in b.SIDES or key not in (*arms, "pairs"):
        raise ValueError("Unknown row or dataset")
    sys.path.insert(0,str(b.SIM))
    from experiments.pamf_lora_main.data import TARGET
    archive = HISTORY/"official-target.zip" if side=="lora" else None
    groups = b.SPLITS if side=="wisig" else dict.fromkeys(TARGET,2000)
    root = folder/side
    keys = arms if key=="pairs" else [key]
    arrays = {k:validate(root/k,side,k,groups) for k in keys}
    if key=="pairs":
        arrays.update({k:validate(ROOT/side/k,side,k,groups) for k in controls})
    original, ids = validate(origin(side),side,"LCD6",groups)
    for data, order in arrays.values():
        if not np.array_equal(data[:,:,0],original[:,:,0]) or any(
                not np.array_equal(order[g],ids[g]) for g in groups):
            raise ValueError("Different input or physical ordering")
    _, truth, strata = load(root/keys[0],side,keys[0],archive)
    if key=="pairs":
        result = {}
        for i,k in enumerate(arms):
            result[k] = {r:compare(arrays[k][0],arrays[r][0],truth,strata["rx"]) for r in (*controls, *arms[:i])}
        b.save(root/"contrasts.json",result)
    else:
        score(root/key,side,key,archive)
        b.save(root/key/"paired.json",compare(arrays[key][0],original,truth,strata["rx"]))
    print("SCORED_COMPLETE",side,key,flush=True)


if __name__=="__main__":
    run(*sys.argv[1:])
