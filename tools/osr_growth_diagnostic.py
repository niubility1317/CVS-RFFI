"""Post-score separation of raw kernel growth, its calibration and the final gate."""
from pathlib import Path
import sys
import json
import numpy as np
from scipy.special import softmax

from experiments.osr.score import weights,ranking
from experiments.pamf_phase2_practical.io import read,require


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    require(read(root/'summary/status.json')['complete'],'Requires complete prediction and scoring')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([i['id'] for i in truth['queries']])
    days=np.array([i['day'] for i in truth['queries']])
    y=np.array([i['y'] for i in truth['queries']])
    rows=[]
    last=0
    for n in cfg['stages']:
        old=runs/'20261226-phase2-osr-continual-wisig-s2026092701-r72'/'osr'
        with np.load(old/f'pred-{n}.npz') as r, np.load(root/'osr'/f'pred-{n}.npz') as f:
            require(np.array_equal(r['ids'],ids) and np.array_equal(f['ids'],ids),'Prediction order')
            prior=r['predictive'][:,2]
            z=f['predictive']
            h=f['evidence'][:,n:2*n]
            s=f['score']
            if not last:
                require(np.array_equal(s[:,4:],np.repeat(s[:,4:5],4,axis=1)),'Unexpected initial change')
                last,prev=n,prior
                continue
            require(np.allclose(prior,z[:,0],rtol=0,atol=1e-9)
                    and np.allclose((prior-prev)/(n-last),z[:,1],rtol=0,atol=1e-9),
                    'Broken level or prefix comparison')
        with np.load(root/'osr'/f'state-{n}.npz') as f:
            rule=f[f'gain_{n}']
        p=softmax(h,axis=1)[:,last:].sum(1)
        for day in ('all',*np.unique(days)):
            mask=(days==day) if day!='all' else np.ones(len(y),bool)
            batch=(y>=last)&(y<n)&mask
            fixed=(y>=26)&mask
            older=(y<last)&mask
            def auc(signal,positive=batch):
                return ranking(signal,weights(y,positive),weights(y,fixed),batch)['auc']
            for j,arm in enumerate(('level','prefix','conditional')):
                value=z[:,j]
                delta=s[:,5+j]-s[:,4]
                mid,slope=rule[:,j]
                raw=np.tanh(.5*(value-mid)*slope)
                require(np.allclose(raw*p,delta),'Unexpected batch weighting')
                rows.append(dict(n=n,day=str(day),arm=arm,center=float(mid),slope=float(slope),
                    evidence_auc=auc(value),calibrated_auc=auc(raw),weighted_auc=auc(delta),
                    batch_mass_auc=auc(p),r67_auc=auc(s[:,4]),gate_auc=auc(s[:,5+j]),
                    gate_old_auc=auc(s[:,5+j],older),batch_mean=float(delta[batch].mean()),
                    fixed_mean=float(delta[fixed].mean()),old_mean=float(delta[older].mean()),
                    weight_batch=float(p[batch].mean()),weight_fixed=float(p[fixed].mean()),
                    better=sum(auc(value,mask&(y==t))>.5 for t in range(last,n)),count=n-last))
        last,prev=n,prior
    return rows


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
