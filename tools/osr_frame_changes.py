"""Aggregate membership changes from per-device counts and audited paired conversions."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from experiments.osr import frame_margin as m, frames as f


def table(dest, rows):
    with dest.open('x',encoding='utf-8-sig',newline='') as stream:
        w=csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def check(base,out):
    rows=[]
    for path in sorted(base.glob("*/*/state-*.npz")):
        model=m.State.load(path)
        if len(model.sizes)<2:continue
        nc=model.sizes[-2]
        z=model.x.astype(float)
        old=[];pos=[]
        for j in range(5):
            center=np.delete(z,j,axis=1).mean(axis=1)
            ds=((z[:,j,None]-center[None])**2).mean(-1)/1.25
            ds[np.arange(nc),np.arange(nc)]=np.inf
            v=ds[:,:nc].min(1)-ds[:,nc:].min(1)
            old.append(v[:nc]);pos.append(v[nc:])
        o=np.concatenate(old);p=np.concatenate(pos)
        for i,name in enumerate(f.FEATURES):
            hard,mm,low=model.limits[-1,:,i]
            rows.append(dict(dataset=path.parents[1].name,rx=path.parent.name,n=len(z),feature=name,negative_high=hard,positive_low=low,midpoint=mm,old=len(o),new=len(p),new_pass_strict=int((p[:,i]>=hard).sum()),new_pass_middle=int((p[:,i]>=mm).sum()),old_pass_middle=int((o[:,i]>=mm).sum())))
    table(out/'support.csv', rows)
    a=json.loads((base/'metrics.json').read_text('utf8'))
    device=json.loads((base/'device.json').read_text('utf8'))
    result=[]
    for row in a:
        if 'growth' not in row:
            continue
        n = row['n']
        state=m.State.load(base/row['dataset']/str(row['enroll_rx'])/f'state-{n}.npz')
        batch=set(state.names[-2:])
        def count(v):
            group=[d for d in device if d['tx'] in batch and d['n']==v and
                   all(d[k]==row[k] for k in ('dataset','enroll_rx','probe_rx','arm'))]
            assert sum(r['count'] for r in group)==80
            return sum(r['accepted'] for r in group)
        prior, after = count(n-2), count(n)
        added = round(80*row['conversion'])
        lost = prior+added-after
        assert 0<=lost<=prior and 0<=added<=80-prior
        result.append({**{k:row[k] for k in ('dataset','enroll_rx','probe_rx','arm','n','opened','closed')},
                       'before':prior,'after':after,'rejected_before':80-prior,'gained':added,'lost':lost})
    table(out/'conversion.csv',result)


if __name__=='__main__':
    check(*map(Path,sys.argv[1:]))
