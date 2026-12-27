"""Compare the same physical holdouts under K3 stress and K4 fits; no formal query access."""
import argparse
import csv
from pathlib import Path

import numpy as np

from tools.scalr_rotate_support import decisions


def compare(folder):
    for rx in ('1-1','14-7'):
        for seed in range(1,25):
            for shots,prefix in ((4,''),(3,'k3_')):
                with np.load(folder/f'{prefix}{rx}_{seed:03d}.npz',allow_pickle=False) as z:
                    d=dict(z)
                y=d['y']
                if shots==4:
                    order=d['classes']
                elif not np.array_equal(order,d['classes']):
                    raise ValueError('Mismatched class schedule')
                labels=d['classes'][y]
                baseline=list(decisions(d,'accord'))
                for arm in ('rephase','concord','accord','reconcile_rank','reconcile_credit',
                            'reconcile_delta','reconcile_off','reconcile'):
                    series=list(decisions(d,arm))
                    for prev,score,ref in zip(series[:-1],series[1:],baseline[1:],strict=True):
                        k,n=prev.shape[1],score.shape[1]
                        left=prev.argmax(1)==y
                        right=score.argmax(1)==y
                        alt=ref.argmax(1)==y
                        cohort=score[:,:6].argmax(1)
                        b=series[0].argmax(1)
                        row=dict(rx=rx,order=seed,split='study' if seed<=18 else 'reserved',shots=shots,
                                 n=n-6,arm=arm,internal_fixed=int(((b!=y)&(cohort==y)).sum()),
                                 internal_broken=int(((b==y)&(cohort!=y)).sum()),
                                 displaced=int(((cohort==y)&~right).sum()))
                        for tag,active in [('old',y<6),('new',(y>=6)&(y<n)),('current',(y>=k)&(y<n))]:
                            row[tag+'_n']=int(active.sum())
                            row[tag+'_correct']=int((active&right).sum())
                            row[tag+'_fixed']=int((active&right&~alt).sum())
                            row[tag+'_broken']=int((active&~right&alt).sum())
                        for tag,active in [('old',y<6),('previous',(y>=6)&(y<k))]:
                            row[tag+'_prior']=int((active&left).sum())
                            row[tag+'_lost']=int((active&left&~right).sum())
                        delta=(right.astype(int)-alt.astype(int))*(y<n)
                        diffs=np.bincount(labels,weights=delta,minlength=len(order)).astype(int)
                        row.update({'delta_'+str(i):int(v) for i,v in enumerate(diffs)})
                        yield row


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('cache',type=Path)
    ap.add_argument('output',type=Path)
    args=ap.parse_args()
    rows=list(compare(args.cache))
    with args.output.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
