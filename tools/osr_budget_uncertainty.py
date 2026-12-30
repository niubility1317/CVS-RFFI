"""Paired transmitter bootstrap of the frozen trajectory. This script never outputs a decision threshold."""
import json
import sys
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def auc_by_tx(y,score,n):
    ids=np.unique(y)
    keep=ids[ids<n]
    other=ids[ids>=n]
    result=np.zeros((len(keep),len(other)))
    for j,negative in enumerate(other):
        ref=np.sort(score[y==negative])
        wins=(np.searchsorted(ref,score,side='left')+np.searchsorted(ref,score,side='right'))/(2.*len(ref))
        result[:,j]=[wins[y==i].mean() for i in keep]
    return keep,other,result


def sample_weights(rng,reps):
    counts=[6,2,3,5,10,10]
    return np.concatenate([rng.multinomial(s,np.full(s,1./s),size=reps) for s in counts],axis=1)


def summarise(values):
    data=values[np.isfinite(values)]
    if len(data)==0:
        return dict(draws=0,interval=None,fraction_above_80=None)
    return dict(draws=len(data),interval=np.quantile(data,[.025,.975]).tolist(),
                fraction_above_80=float(np.mean(data>.80)))


def analyze(root,arm):
    status=read(root/'summary/status.json')
    assert status['complete'] and status['predictions']==5
    original=root.parent/'20261226-phase2-osr-continual-wisig-s2026092701-r02'
    truth=read(original/'private/truth.json')['queries']
    y=np.array([v['y'] for v in truth])
    day=np.array([v['day'] for v in truth])
    scene=np.array([v['scene'] for v in truth])
    groups={'all':np.ones(len(y),bool)}
    for k in (day,scene):
        groups.update({str(s):k==s for s in np.unique(k)})
    groups.update({d+'/'+s:(day==d)&(scene==s) for d in np.unique(day) for s in np.unique(scene)})
    seed=2026123018
    w=sample_weights(np.random.default_rng(seed),5000)
    summary=read(root/'summary/metrics.json')+read(root/'summary/dates_by_scene.json')
    reference={(r['n'],r['subset']):r['auc'] for r in summary if r['arm']==arm}
    records=[]
    paths={}
    for n in (6,8,11,16,26):
        with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
            order={k:i for i,k in enumerate(f['ids'])}
            ix=[order[v['id']] for v in truth]
            s=f['scores'][ix,f['arms'].tolist().index(arm)]
        for label,mask in groups.items():
            a,b,u=auc_by_tx(y[mask],s[mask],n)
            if len(a)*len(b)==0:
                continue
            assert abs(float(u.mean())-reference[n,label])<1.e-10
            p=w[:,a]
            q=w[:,b]
            denom=p.sum(1)*q.sum(1)
            draws=np.divide(((p@u)*q).sum(1),denom,out=np.full(len(w),np.nan),where=denom>0)
            records.append(dict(n=n,subset=label,auc=float(u.mean()),known_tx=len(a),unknown_tx=len(b),
                                known_packets=int((mask&(y<n)).sum()),unknown_packets=int((mask&(y>=n)).sum()),
                                **summarise(draws)))
            key='joint' if '/' in label else 'date' if label.startswith('2021_') else 'scene' if label.startswith('practical') else 'all'
            paths.setdefault(key,[]).append((draws,float(u.mean())))
    output={}
    for group,series in paths.items():
        low=np.stack([x for x,_ in series]).min(0)
        output[group]=dict(minimum=min(v for _,v in series),cells=len(series),**summarise(low))
    return dict(run=root.name,arm=arm,repeats=5000,seed=seed,conditioning='fixed gallery and fitted states',
         units='resample transmitters within each arrival cohort, reuse weights across every cell and stage',
         minimum=output,rows=records)


if __name__=='__main__':
    print(json.dumps(analyze(Path('runs')/sys.argv[1],sys.argv[2])))
