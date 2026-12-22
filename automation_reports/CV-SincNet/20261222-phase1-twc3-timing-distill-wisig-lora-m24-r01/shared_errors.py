"""Compare joint misses after frozen evaluation of both generations. No per-packet model choice."""
import json
import sys

import numpy as np
import bindings as b
import dcr4_front_run as old
import twc_periodic_run as periodic
import twc_jacobian_run as jacobian
import twc_multipath_run as multipath
import twc_cycle_modes_run as cyclic
import twc_filtered_modes_run as filtered
import twc_frequency_run as frequency
import twc_timing_run as timing
import twc_local_projection_run as refine
from score import load, validate
from score_coordinate_seeds import HISTORY

sys.path.insert(0,str(b.SIM))
from experiments.pamf_lora_main.data import TARGET

EARLY = (periodic,jacobian,multipath,cyclic,filtered,frequency)
NEW = (refine,timing)


def run(side):
    for stage in (*EARLY,*NEW):
        assert (stage.ROOT/"finished.json").is_file()
        assert all((stage.ROOT/side/k/"paired.json").is_file() for k in stage.q.KEYS)
    groups = b.SPLITS if side=="wisig" else dict.fromkeys(TARGET,2000)
    folder = old.parent_path(side,"DCR4")
    ref,ids = validate(folder,side,"DCR4",groups)
    archive = HISTORY/"official-target.zip" if side=="lora" else None
    _,truth,_ = load(folder,side,"DCR4",archive)
    def hit(stage,k):
        a,packet = validate(stage.ROOT/side/k,side,k,groups)
        assert np.array_equal(ref[:,:,0],a[:,:,0])
        assert all(np.array_equal(ids[g],packet[g]) for g in ids)
        result = a[:,:,1]==truth
        counts = json.loads((stage.ROOT/side/k/"metrics.json").read_text())["summary"]
        assert all(int(result[i].sum())==counts[v]["restored"]["correct"]
                   for i,v in enumerate(b.VIEWS))
        return result
    base = ref[:,:,1]==truth
    all_hits = {k:hit(stage,k) for stage in (*EARLY,*NEW) for k in stage.q.KEYS}
    assert len(all_hits)==96
    rows = []
    for name,stages in (("previous72",EARLY),("new24",NEW),("all96",EARLY+NEW)):
        group = np.stack([all_hits[k] for s in stages for k in s.q.KEYS])
        miss = base & ~group.any(0)
        kept = group.all(0)
        for k in ["FRQ9","FRQ11","LRP1","TSD10","TSD0","TSD3","LRP9","TSD9","TSD1","TSD2"]:
            current = all_hits[k]
            for i,view in enumerate((*b.VIEWS,"six","urban_mid_low")):
                span = slice(1,None) if view=="six" else slice(5,None) if view=="urban_mid_low" else slice(i,i+1)
                now,prior,correct = current[span],all_hits["FRQ9"][span],base[span]
                fixed = int((~prior&now).sum())
                harmed = int((prior&~now).sum())
                dcr_fix = int((~correct&now).sum())
                dcr_harm = int((correct&~now).sum())
                rows.append(dict(side=side,reference=name,key=k,view=view,n=now.size,
                     shared_misses=int(miss[span].sum()),
                     recovered_shared_misses=int((miss[span]&now).sum()),
                     shared_correct=int(kept[span].sum()),
                     lost_shared_correct=int((kept[span]&~now).sum()),
                     fix_vs_FRQ9=fixed,harm_vs_FRQ9=harmed,net_vs_FRQ9=fixed-harmed,
                     fix_vs_DCR4=dcr_fix,harm_vs_DCR4=dcr_harm,net_vs_DCR4=dcr_fix-dcr_harm))
    return rows


if __name__=="__main__":
    print(json.dumps([r for side in b.SIDES for r in run(side)]))
