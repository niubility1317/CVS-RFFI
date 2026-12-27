"""Decompose the frozen role estimates, without changing the registration state."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import softmax

from experiments.osr.role_mixture import coordinates,ratios
from experiments.osr.score import ranking,weights
from experiments.pamf_phase2_practical.io import read,require


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    require(read(root/'summary/status.json')['complete'],'Need complete scored row')
    t=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([q['id'] for q in t['queries']])
    days=np.array([q['day'] for q in t['queries']])
    y=np.array([q['y'] for q in t['queries']])
    out=[]
    for m,n in zip(cfg['stages'],cfg['stages'][1:]):
        with np.load(root/'osr'/f'state-{n}.npz') as f:
            rule=f[f'roles_{n}']
        with np.load(root/'osr'/f'pred-{n}.npz') as f:
            require(np.array_equal(f['ids'],ids),'Query mismatch')
            h=f['evidence'][:,n:2*n]
            cov=f['predictive']
            s=f['score']
        x=coordinates(cov,m,n-m)
        val=x@rule[:,:2].T+rule[:,2]
        p=softmax(h,axis=1)[:,m:].sum(1)
        b=ratios(h,cov,m,rule)
        require(np.allclose(np.tanh(.5*b),s[:,6:8]-s[:,4:5]),'Different role adjustment')
        for day in ('all',*np.unique(days)):
            mask=days==day if day!='all' else np.ones(len(y),bool)
            past=mask&(y<m)
            batch=mask&(y>=m)&(y<n)
            fixed=mask&(y>=26)
            for key,v in [('old_span',x[:,0]),('gain',x[:,1]),('new_weight',p),
                           ('old_ratio',val[:,0]),('new_ratio',val[:,1]),
                           ('neutral',b[:,0]),('mixed',b[:,1])]:
                def auc(sel):
                    return ranking(v,weights(y,sel),weights(y,fixed),sel)['auc']
                out.append(dict(n=n,day=day,evidence=key,old_auc=auc(past),batch_auc=auc(batch),
                    old_mean=float(v[past].mean()),batch_mean=float(v[batch].mean()),
                    fixed_mean=float(v[fixed].mean()),
                    opened_fixed=int((fixed&(s[:,6]<0)&(s[:,7]>=0)).sum()),
                    closed_fixed=int((fixed&(s[:,6]>=0)&(s[:,7]<0)).sum())))
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
