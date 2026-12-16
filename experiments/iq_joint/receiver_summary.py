"""Paired receiver resampling for aggregate, already-scored seven-scene comparisons."""
import csv
import json
from pathlib import Path
import sys

import numpy as np


def bootstrap(summary,output):
    d=json.loads(summary.read_text(encoding="utf8"))
    data=d["input"]
    rng=np.random.default_rng(2026121792)
    sample=[rng.integers(0,n,(20000,n)) for n in (7,15)]
    with output.open("x",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["model","base","W_diff","W_lo","W_hi","L_diff","L_lo","L_hi",
                    "mean_diff","mean_lo","mean_hi","W_up","W_down","L_up","L_down"])
        for a,b in d["pairs"]:
            rows,paired,signs=[],[],[]
            for j,ids in enumerate(sample):
                left,right=np.array(data[a][j]),np.array(data[b][j])
                if (left.shape!=(ids.shape[1],2) or right.shape!=left.shape or
                        not np.array_equal(left[:,0],right[:,0]) or (left[:,0]<=0).any()):
                    raise ValueError("Mismatched receiver counts")
                change=left[:,1]-right[:,1]
                boot=100*change[ids].sum(1)/left[:,0][ids].sum(1)
                paired.append(boot)
                rows.extend([100*change.sum()/left[:,0].sum(),*np.quantile(boot,[.025,.975])])
                signs.extend([int((change>0).sum()),int((change<0).sum())])
            w.writerow([a,b,*rows,(rows[0]+rows[3])/2,
                        *np.quantile(np.mean(paired,axis=0),[.025,.975]),*signs])


if __name__=="__main__":
    bootstrap(Path(sys.argv[1]),Path(sys.argv[2]))
