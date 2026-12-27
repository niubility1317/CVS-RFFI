"""Paired device-composition sensitivity at frozen operating points; no refitting."""
import csv
from pathlib import Path
import sys
import numpy as np


def data(root,path,n,arm):
    with (root/'devices.csv').open(encoding='utf-8-sig') as f:
        rows=[r for r in csv.DictReader(f) if r['path']==path and int(r['n'])==n and r['arm']==arm]
    table={(r['role'],r['tx']):r for r in rows}
    assert len(rows)==len(table)==36 and all(int(r['count'])==48 for r in rows)
    return table


def summarize(dest,ref,active_arm='tail_match',controls=('residual_mix','residual_top')):
    rng=np.random.default_rng(2026122765)
    fields=['path','n','control','metric','estimate_pp','p025_pp','p975_pp','delete_min_pp',
            'delete_max_pp','positive_fraction','negative_fraction','resamples']
    records=[]
    for n in (6,11,16,26):
        original=data(dest,'dura',n,active_arm)
        keys=sorted(original)
        order=np.array([g for g,_ in keys])
        known=np.array([bool(original[k]['A']) for k in keys])
        assert known.sum()==n
        # Preserve every role count. Use identical draws for both methods and paths.
        choices=np.zeros((10000,len(keys)),int)
        for role in np.unique(order):
            ix=np.flatnonzero(order==role)
            choices[:,ix]=rng.choice(ix,size=(len(choices),len(ix)))
        for path in ('raw','dura'):
            active=data(dest,path,n,active_arm)
            for arm in controls:
                other=data(ref,path,n,arm)
                assert set(keys)==set(active)==set(other)
                for k in keys:
                    assert active[k]['B']==other[k]['B']
                result={}
                for name,mask in [('A',known),('C',known),('R',~known)]:
                    scores=np.array([[float(x[k][name]) if yes else 0. for k,yes in zip(keys,mask)]
                                     for x in (active,other)])
                    by_deletion=(scores.sum(1,keepdims=True)-scores)/(mask.sum()-mask.astype(int))
                    result[name]=np.column_stack((scores[:,mask].mean(1),by_deletion,
                                                   scores[:,choices[:,mask]].mean(2)))
                a,r=result['A'],result['R']
                result['H']=np.divide(2*a*r,a+r,out=np.zeros_like(a),where=a+r>0)
                for label,value in result.items():
                    diff=(value[0]-value[1])*100
                    empirical=diff[37:]
                    jack=diff[1:37]
                    assert len(empirical)==10000
                    records.append([path,n,arm,label,diff[0],*np.quantile(empirical,[.025,.975]),
                                    jack.min(),jack.max(),(empirical>1e-10).mean(),
                                    (empirical< -1e-10).mean(),len(empirical)])
    with (dest/'paired_devices.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(fields)
        w.writerows(records)


if __name__=='__main__':
    summarize(*(Path(v) for v in sys.argv[1:]))
