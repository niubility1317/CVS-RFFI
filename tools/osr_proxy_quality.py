"""Aggregate role-conditional proxy quality and its relation to frozen R88 nominations."""
from pathlib import Path
import json
import sys

import numpy as np
from experiments.pamf_phase2_practical.io import read,require


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    require(read(root/'summary/status.json')['complete'],'After scoring only')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([v['id'] for v in truth['queries']])
    days=np.array([v['day'] for v in truth['queries']])
    y=np.array([v['y'] for v in truth['queries']])
    rows=[]
    for n in cfg['stages']:
        with np.load(root/'osr'/f'pred-{n}.npz') as f, \
             np.load(root/'osr'/f'state-{n}.npz') as state, \
             np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as head:
            require(all(np.array_equal(g['ids'],ids) and g['names'].tolist()==truth['roster'][:n]
                        for g in (f,head)),'Unmatched IDs')
            r=head['y']
            z=f['predictive']
            scores=f['score']
            p=z[:,1].argmax(1)
            v=z.mean(1)
            main=v[np.arange(len(v)),r]
            v[np.arange(len(v)),r]=-np.inf
            alt=v.max(1)
            rule=state[f'proxy_{n}']
            total,correct,omitted=state[f'count_{n}'].tolist()
            require(total==5*n*(n-1) and omitted==5*n,'Wrong folds')
        for day in ('all',*np.unique(days)):
            keep=days==day if day!='all' else np.ones(len(y),bool)
            for name,mask in [('hit',r==y),('miss',(y<n)&(r!=y)),('known',y<n),('unknown',y>=n)]:
                m=keep&mask
                x,a,b=scores[m,5:].T>=0
                rows.append(dict(n=n,day=str(day),role=name,records=int(m.sum()),
                    support_probes=total,support_correct=correct,omitted=omitted,
                    support_hit=correct/total,proxy_matches_r88=float(np.mean(r[m]==p[m])),
                    proxy_correct=float(np.mean(p[m]==y[m])) if name!='unknown' else None,
                    r88_correct=float(np.mean(r[m]==y[m])) if name!='unknown' else None,
                    score_mean=float(main[m].mean()),other_mean=float(alt[m].mean()),
                    end_rescued=int((b&~a).sum()),end_blocked=int((~b&a).sum()),
                    original=int(x.sum()),single=int(a.sum()),pair=int(b.sum()),
                    only_weight=float(rule[0,0]),claim_weight=float(rule[1,0]),other_weight=float(rule[1,1])))
    return rows


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
