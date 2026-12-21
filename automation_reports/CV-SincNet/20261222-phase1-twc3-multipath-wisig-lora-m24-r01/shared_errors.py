"""Aggregate shared errors of fixed students. No per-example predictions are selected."""
import json
import sys
import numpy as np
import bindings as b
import twc_jacobian_run as j
import twc_multipath_run as m
import twc_periodic_run as p
import dcr4_front_run as old
from score import validate, load
from score_coordinate_seeds import HISTORY

sys.path.insert(0,str(b.SIM))
from experiments.pamf_lora_main.data import TARGET


def run(side):
    for stage in (p,j,m):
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
    prev = np.stack([hit(stage.ROOT,k) for stage in (p,j) for k in stage.q.KEYS])
    oldmiss = base & ~prev.any(0)
    oldgood = prev.all(0)
    reference = hit(p.ROOT,"PWC10")
    rows = []
    for k in m.q.KEYS:
        current = hit(m.ROOT,k)
        for ix,view in enumerate((*b.VIEWS,"six","urban_mid_low")):
            span = slice(1,None) if view=="six" else slice(5,None) if view=="urban_mid_low" else slice(ix,ix+1)
            before,now = reference[span],current[span]
            missed,good = oldmiss[span],oldgood[span]
            corrected = int((missed&now).sum())
            lost = int((good&~now).sum())
            gain = int((~before&now).sum())
            harm = int((before&~now).sum())
            assert corrected<=gain and lost<=harm
            rows.append(dict(side=side,key=k,view=view,n=now.size,shared_misses=int(missed.sum()),
                             corrected_shared_misses=corrected,all_prior_right=int(good.sum()),
                             new_errors_on_all_right=lost,fix_vs_PWC10=gain,harm_vs_PWC10=harm,
                             net_vs_PWC10=gain-harm,net_vs_DCR4=int(now.sum()-base[span].sum())))
    return rows


if __name__=="__main__":
    print(json.dumps([r for side in b.SIDES for r in run(side)]))
