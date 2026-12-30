"""Truth-side paired diagnostics. Returns aggregates only after complete immutable predictions."""
import json
from pathlib import Path
import sys

import numpy as np


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def blocks(y,n,s):
    a=np.empty((s.shape[1],n,36-n))
    for col,x in enumerate(s.T):
        positive=x[y<n]
        classes=y[y<n]
        for j in range(n,36):
            u=np.sort(x[y==j])
            w=(np.searchsorted(u,positive,'left')+np.searchsorted(u,positive,'right'))/(2.*len(u))
            a[col,:,j-n]=np.bincount(classes,weights=w)/np.bincount(classes)
    return a


def analyze(root,reference):
    status=read(root/'summary/status.json')
    assert status['complete'] and status['queries']==1728 and status['predictions']==5
    arms=status['arms']
    lead=arms.index(status['primary'])
    full={(r['arm'],r['n']):r for r in read(root/'summary/metrics.json') if r['subset']=='all'}
    truth=read(root.parent/reference/'private/truth.json')
    ids=[v['id'] for v in truth['queries']]
    y=np.array([v['y'] for v in truth['queries']])
    assert np.array_equal(np.bincount(y),np.full(36,48))
    rng=np.random.default_rng(2026123030)
    rows=[]
    history=[]
    for n in (6,8,11,16,26):
        with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
            assert list(f['arms'])==arms
            order={v:i for i,v in enumerate(f['ids'])}
            ix=np.array([order[k] for k in ids])
            a,p,s=f['anchor'][ix],f['pred'][ix],f['scores'][ix]
        acc=s[:,lead]>=0
        known=y<n
        valid=known&acc&(p==y)
        history.append((known,acc,p==y))
        auc=blocks(y,n,s)
        assert all(abs(auc[i].mean()-full[key,n]['auc'])<1.e-10 for i,key in enumerate(arms))
        w=rng.multinomial(n,np.full(n,1/n),size=2000)/n
        u=rng.multinomial(36-n,np.full(36-n,1/(36-n)),size=2000)/(36-n)
        for i,arm in enumerate(arms):
            diff=auc[lead]-auc[i]
            draws=((w@diff)*u).sum(1)
            other=s[:,i]>=0
            got=other&known&((a if arm=='anchor_lr' else p)==y)
            wrong=known&acc&~valid
            prior_wrong=known&other&~got
            def paired(before,after,weights,where):
                d=np.bincount(y,weights=(after.astype(float)-before),minlength=36)[where]/48.
                expected=weights@d
                return dict(delta=float(d.mean()),interval=np.quantile(expected,[.025,.975]).tolist(),
                            increased_devices=int((d>0).sum()),decreased_devices=int((d<0).sum()))
            correct_change=paired(got,valid,w,slice(0,n))
            rejection_change=paired(~other,~acc,u,slice(n,None))
            wrong_change=paired(prior_wrong,wrong,w,slice(0,n))
            for metric,stat in [('A',correct_change),('R',rejection_change),('W',wrong_change)]:
                assert abs(full[arms[lead],n][metric]-full[arm,n][metric]-stat['delta'])<1.e-10
            rows.append(dict(n=n,arm=arm,delta=float(diff.mean()),
                      interval=np.quantile(draws,[.025,.975]).tolist(),
                      A=correct_change,R=rejection_change,W=wrong_change,
                      added_wrong=int((wrong&~prior_wrong).sum()),removed_wrong=int((prior_wrong&~wrong).sum()),
                      gained=int((valid&~got).sum()),lost=int((got&~valid).sum()),
                      added_false=int((~known&acc&~other).sum()),removed_false=int((~known&~acc&other).sum())))
    registered=(y>=6)&(y<26)
    old=np.logical_and.reduce([k|~a for k,a,h in history])
    new=np.logical_and.reduce([~k|(a&h) for k,a,h in history])
    fixed=y>=26
    return dict(comparisons=rows,seed=2026123030,bootstrap_draws=2000,units='independent TX resampling by known/unknown role',
                incoming=int(registered.sum()),rejected_before=int((registered&old).sum()),
                received_correct_after=int((registered&new).sum()),both=int((registered&old&new).sum()),
                ever_false=int((fixed&~old).sum()),always_false=int((fixed&np.logical_and.reduce(
                [a for _,a,_ in history])).sum()))


if __name__=='__main__':
    print(json.dumps(analyze(Path(sys.argv[1]),sys.argv[2])))
