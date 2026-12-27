"""Replay residual ranking on disjoint P01 support folds without opening any query."""
import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tools.scalr_rotate_support import decisions, folds, held, load_support, renew


def responses(d,features,ids,seed,shots):
    take=(5*d['classes'][:,None]+np.arange(5)).ravel()
    y=d['y']
    assert np.array_equal(d['teacher'],features['teacher_probs'][take])
    for n in (11,16,26):
        scores=np.full((2,len(y),n),np.nan)
        for tr,te in folds(y,ids[take],seed,shots=shots):
            tr=tr[y[tr]<n]
            assert set(ids[take[tr]]).isdisjoint(ids[take[te]])
            prefix=SimpleNamespace(y=y[tr],features=held.subset(features,take[tr]),names=range(n))
            x=renew.residual_blocks(held.subset(features,take[te]))
            scores[:,te]=np.stack(renew.residual_scores(x,prefix))
        assert np.isfinite(scores).all()
        d['contrast'+str(n)]=scores


def compare(root,folder):
    for rx in ('1-1','14-7'):
        features,ids,_=load_support(root,rx)
        for seed in range(1,31):
            for shots,pre in ((4,''),(3,'k3_')):
                with np.load(folder/f'{pre}{rx}_{seed:03d}.npz',allow_pickle=False) as z:
                    d=dict(z)
                responses(d,features,ids,seed,shots)
                y=d['y']
                cohort=d['classes'][y]
                ref=list(decisions(d,'reconcile'))
                for key in ('reconcile','contrast_rank','contrast_gate','contrast_mean','contrast'):
                    series=list(decisions(d,key))
                    for prev,out,baseline in zip(series[:-1],series[1:],ref[1:],strict=True):
                        k,n=prev.shape[1],out.shape[1]
                        row=dict(rx=rx,order=seed,split='study' if seed<=24 else 'reserved',
                                 shots=shots,n=n-6,arm=key)
                        hit=out.argmax(1)==y
                        prior=prev.argmax(1)==y
                        previous=baseline.argmax(1)==y
                        for tag,active in [('old',y<6),('new',(y>=6)&(y<n)),('current',(y>=k)&(y<n))]:
                            row[tag+'_n']=int(active.sum())
                            row[tag+'_correct']=int((active&hit).sum())
                            row[tag+'_fixed']=int((active&hit&~previous).sum())
                            row[tag+'_broken']=int((active&~hit&previous).sum())
                        row['old_lost']=int(((y<6)&prior&~hit).sum())
                        delta=(hit.astype(int)-previous.astype(int))*(y<n)
                        diffs=np.bincount(cohort,weights=delta,minlength=len(d['classes'])).astype(int)
                        row.update({'delta_'+str(i):int(v) for i,v in enumerate(diffs)})
                        yield row


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('cache',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    rows=list(compare(args.root,args.cache))
    with args.output.open('x',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
