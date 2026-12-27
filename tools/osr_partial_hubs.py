"""Truth-side concentration and recurrence of agreed false identifications."""
import json
from pathlib import Path
import sys

import numpy as np
from experiments.pamf_phase2_practical.io import read,require


def calculate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    require(read(root/'summary/status.json')['complete'],'Need scored predictions')
    t=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([r['id'] for r in t['queries']])
    y=np.array([r['y'] for r in t['queries']])
    days=np.array([r['day'] for r in t['queries']])
    roster=t['roster']
    rows=[]
    persistent=np.ones(len(y),bool)
    for n in cfg['stages']:
        with np.load(root/'osr'/f'pred-{n}.npz') as f, np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as c:
            require(np.array_equal(ids,f['ids']) and np.array_equal(ids,c['ids']),'Wrong query order')
            band,pamf=f['predictive'].argmax(2).T
            r88=c['y']
            ok=f['score'][:,7]>=0
        persistent&=ok
        agree=band==pamf
        for subset,mask in [('unknown',(y>=n)&ok),('permanent',(y>=26)&ok),
                            ('always',(y>=26)&persistent),('correct',(y<n)&ok&(y==r88))]:
            for j in range(n):
                sel=mask&agree&(band==j)
                names=np.unique(y[sel])
                counts=np.bincount(y[sel],minlength=len(roster))
                m=int(counts.argmax())
                by_day=[np.bincount(y[sel&(days==d)],minlength=len(roster)) for d in np.unique(days)]
                rows.append(dict(n=n,subset=subset,tx=roster[j],accepted=int(mask.sum()),both=int(sel.sum()),
                    triple=int((sel&(r88==j)).sum()),tx_count=len(names),main=roster[m] if counts[m] else '',
                    major_count=int(counts[m]),same_pairs=int(by_day[0]@by_day[1]),
                    all_pairs=int(by_day[0].sum()*by_day[1].sum()),day1=int(by_day[0].sum()),day2=int(by_day[1].sum())))
    return rows


if __name__=='__main__':
    print(json.dumps(calculate(read(sys.argv[1])),allow_nan=False))
