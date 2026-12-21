"""Post-freeze matched cross-family contrasts, using the existing independent scorer."""
import json
import sys
import numpy as np
import bindings as b
import sfx5_observation_run as obs
import sfx5_mobile_run as cycle
import sfx5_progressive_run as staged
from score import load,validate
from score_coordinate_seeds import HISTORY
from score_lcf_prune import compare

sys.path.insert(0,str(b.SIM))
from experiments.pamf_lora_main.data import TARGET

def compare_sources(side):
    groups = b.SPLITS if side=="wisig" else dict.fromkeys(TARGET,2000)
    archive = HISTORY/"official-target.zip" if side=="lora" else None
    refs = {**{k:["OMD2"] for k in staged.p.KEYS},
            **{k:["SMD"+k[-1]] for k in obs.o.KEYS}}
    roots = {"PKD":staged.ROOT,"OMD":obs.ROOT,"SMD":cycle.ROOT}
    for root in roots.values():
        assert (root/"finished.json").is_file()
    all_keys = set(refs) | {x[0] for x in refs.values()}
    arrays = {k:validate(roots[k[:3]]/side/k,side,k,groups) for k in all_keys}
    base, ids = arrays["OMD2"]
    for a,order in arrays.values():
        assert np.array_equal(a[:,:,0],base[:,:,0]) and all(np.array_equal(order[z],ids[z]) for z in groups)
    _,truth,strata = load(obs.ROOT/side/"OMD2",side,"OMD2",archive)
    return {k:{v:compare(arrays[k][0],arrays[v][0],truth,strata["rx"]) for v in refs[k]} for k in refs}

print(json.dumps({s:compare_sources(s) for s in b.SIDES},separators=(",",":")))
