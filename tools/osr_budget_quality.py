"""Post-score analysis of frozen decisions by enrollment-defined observation quality.

Group boundaries have no role in training or admission. Only aggregates are exported.
"""
from pathlib import Path
import json
import sys

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def profile(x):
    # Same cyclic STF residual as in the physical verifier. No predicted names or
    # true channel labels enter this calculation.
    from experiments.osr.budget_quotient import measure
    profile=measure(x)
    noise=profile[-1][:,3]
    projection=profile[-1][:,2]
    notches=1.-profile[2].mean(1)
    return np.column_stack((noise,projection,notches))


def summarize(runs):
    from experiments.osr.score import metrics
    from experiments.osr.budget_interface import original,support,check
    roots=Path('runs')
    stats=[]
    for run in runs:
        root=roots/run
        st=read(root/'summary/status.json')
        assert st['complete'] and st['predictions']==5 and st['queries']==1728
        c=read(Path('releases')/(run+'-release')/'configs'/('osr_budget_'+run.rsplit('-r',1)[1]+'.json'))
        check(c)
        stats.append((run,st,c))
    assert len({st['capsule'] for _,st,_ in stats})==1
    cap,_=original(roots)
    with np.load(cap/'query.npz',allow_pickle=False) as f:
        keys=f['ids']
        q=profile(f['iq'])
    masks={}
    enrollment=[]
    for n,_,_,_,_,x in support(roots,stats[0][2]):
        enrollment.append(profile(x))
        limits=np.quantile(np.concatenate(enrollment),[.25,.5,.75],axis=0)
        masks[n]={}
        for j,name in enumerate(('stf_residual','frequency_error','spectral_uncertainty')):
            bins=np.searchsorted(limits[:,j],q[:,j])
            for k in range(4):
                masks[n][name,k+1]=bins==k
    # All referenced policies and diagnostic masks are fixed before joining the truth.
    truth=read(roots/stats[0][2]['reference_run']/'private/truth.json')
    index={v['id']:v for v in truth['queries']}
    y=np.array([index[i]['y'] for i in keys])
    low=np.array([index[i]['scene']=='practical_low_urban' for i in keys])
    rows=[]
    for run,st,c in stats:
        for n in c['stages']:
            with np.load(roots/run/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
                assert np.array_equal(f['ids'],keys) and f['arms'][0]==st['primary']
                p=f['pred']
                s=f['scores'][:,0]
            for (kind,group),mask in masks[n].items():
                for source,sel in [('all',mask),('low_urban',low&mask),('other',~low&mask)]:
                    a=metrics(y[sel],n,p[sel],s[sel],[],0,None,26)
                    rows.append(dict(run=run.rsplit('-',1)[1],arm=st['primary'],n=n,measure=kind,
                        quartile=group,scene=source,packets=count(sel),low_packets=count(sel&low),
                        known_devices=len(np.unique(y[sel&(y<n)])),unknown_devices=len(np.unique(y[sel&(y>=n)])),
                        hits=count(sel&(y==p)&(s>=0)),wrong=count(sel&(y<n)&(y!=p)&(s>=0)),
                        false_accept=count(sel&(y>=n)&(s>=0)),
                        **{k:a[k] for k in ('known','unknown','B','C','A','W','R','loss','H','auc','oscr')}))
    return rows


def count(mask):
    return int(np.sum(mask))


if __name__=='__main__':
    assert len(sys.argv)>1
    sys.path.insert(0,str(Path('releases')/(sys.argv[1]+'-release')))
    print(json.dumps(summarize(sys.argv[1:]),allow_nan=False))
