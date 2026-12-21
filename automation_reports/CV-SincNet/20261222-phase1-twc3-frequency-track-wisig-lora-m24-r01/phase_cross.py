"""Only frozen matched prediction arrays. The candidate is always the second endpoint."""
import json
import sys
import numpy as np
import bindings as b
import twc_filtered_modes_run as initial
import twc_frequency_run as adjusted
from score import load,validate
from score_coordinate_seeds import HISTORY
from score_lcf_prune import compare

sys.path.insert(0,str(b.SIM))
from experiments.pamf_lora_main.data import TARGET


def cross(side):
    assert all((m.ROOT/"finished.json").is_file() for m in (initial,adjusted))
    groups = b.SPLITS if side=="wisig" else dict.fromkeys(TARGET,2000)
    archive = HISTORY/"official-target.zip" if side=="lora" else None
    pairs = [
        ("FMR0","FRQ0","local_carrier"),
        ("FMR6","FRQ3","joint_carrier"),
        ("FMR6","FRQ6","spectral"),
        ("FRQ3","FRQ9","spectral_with_carrier"),
        ("FRQ6","FRQ9","carrier_with_spectral"),
        ("FRQ7","FRQ10","carrier_with_spectral_weak"),
        ("FRQ8","FRQ11","carrier_with_spectral_window"),
    ]
    for j in (0,3,6,9):
        pairs.extend([(f"FRQ{j}",f"FRQ{j+1}","weak"),(f"FRQ{j}",f"FRQ{j+2}","window")])
    values = {}
    first = None
    for key in dict.fromkeys(k for first_key,last_key,_ in pairs for k in (first_key,last_key)):
        root = (initial if key.startswith("FMR") else adjusted).ROOT/side/key
        x,order = validate(root,side,key,groups)
        if first is None:
            first,ids = x,order
        assert np.array_equal(x[:,:,0],first[:,:,0])
        assert all(np.array_equal(ids[t],order[t]) for t in groups)
        values[key] = x
    _,truth,strata = load(initial.ROOT/side/"FMR0",side,"FMR0",archive)
    return [(a,k,change,compare(values[k],values[a],truth,strata["rx"])) for a,k,change in pairs]


if __name__=="__main__":
    print(json.dumps({side:cross(side) for side in b.SIDES},separators=(",",":")))
