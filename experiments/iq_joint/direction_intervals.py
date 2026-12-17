"""Paired whole-receiver sampling after averaging model seeds on the same packets."""
import csv
import numpy as np
from panel import DIRECTION_ARMS as CANDIDATES


def estimates(hits,rx,side,n_boot=20000,*,candidates=CANDIDATES):
    receivers,index=np.unique(rx,return_inverse=True)
    n=len(receivers)
    sizes=np.bincount(index)
    draws=np.random.default_rng(2026123110+int(side=="lora")).integers(n,size=(n_boot,n))
    result={}
    for name in candidates:
        # The original A and the two repeats share each evaluation packet and SFD11.
        differences=np.stack([hits[name+suffix].astype(np.int8)-hits["SFD11"].astype(np.int8)
                              for suffix in ("","B","C")])
        for label,views in (("six",slice(1,None)),("clean",slice(0,1)),("low_suburban",slice(3,4)),
                            ("low_urban",slice(6,7))):
            delta=differences[:,views]
            per_rx=np.bincount(index,weights=delta.sum((0,1)))
            scaled=100./(3*delta.shape[1])
            boot=scaled*per_rx[draws].sum(1)/sizes[draws].sum(1)
            result[(name,label)]=(delta.mean((1,2))*100,boot)
    return result


def write_intervals(path,results):
    left,right=results["wisig"],results["lora"]
    with path.open("x",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["arm","scene","side","delta_A","delta_B","delta_C","mean","lower","upper"])
        for k in left:
            for side in ("wisig","lora","equal"):
                if side=="equal":
                    values=(left[k][0]+right[k][0])*.5
                    boot=(left[k][1]+right[k][1])*.5
                else:
                    values,boot=results[side][k]
                w.writerow([*k,side,*values,values.mean(),*np.quantile(boot,[.025,.975])])
