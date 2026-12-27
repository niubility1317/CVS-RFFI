"""Measure conditional ranking and paired costs of candidate binding after independent scoring."""
from pathlib import Path
import json
import sys
import numpy as np
from experiments.pamf_phase2_practical.io import read,require


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    require(read(root/'summary/status.json')['complete'],'Scored records only')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([v['id'] for v in truth['queries']])
    y=np.array([v['y'] for v in truth['queries']])
    names=truth['roster']
    days=np.array([v['day'] for v in truth['queries']])
    rows=[]
    for n in cfg['stages']:
        with np.load(root/'osr'/f'pred-{n}.npz') as f, \
             np.load(root/'osr'/f'state-{n}.npz') as state, \
             np.load(runs/cfg['branch_ref']/'osr'/f'pred-{n}.npz') as prev, \
             np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as head:
            require(all(np.array_equal(h['ids'],ids) and h['names'].tolist()==names[:n]
                        for h in (f,prev,head)),'Mismatched series')
            pred=head['y']
            s=f['score'][:,5:]
            slope=state[f'partial_{n}'][1,2]
            v=f['predictive']
            a,b=v.argmax(2).T
            j=f['evidence'][:,n:2*n].argmax(1)
            require(np.array_equal(v,prev['predictive']) and np.allclose(s[:,0],prev['score'][:,7])
                    and np.array_equal(s[:,0]>=0,prev['score'][:,7]>=0),'Changed R76')
            if slope>=0:
                require(np.all(s[:,1:]<=s[:,0:1]+1.e-10),'Increased above calibrated maximum')
        base=s[:,0]>=0
        same=(a==b)
        agreement=same&(a==j)
        for day in ['all',*np.unique(days)]:
            sel=days==day if day!='all' else np.ones(len(y),bool)
            good=sel&(y==pred)
            u=sel&(y>=n)
            m=(pred[good,None]==pred[None,u])
            for index,label in enumerate(('partial_linked','claim_peak','claim_mean')):
                r=s[:,index]
                accept=r>=0
                diff=(r[good,None]-r[None,u])[m]
                rows.append(dict(n=n,day=day,arm=label,slope=float(slope),pairs=len(diff),
                    within=float(np.mean(diff>0)+.5*np.mean(diff==0)),false=int((u&accept).sum()),
                    true=int((good&accept).sum()),prevented=int((u&base&~accept).sum()),
                    lost=int((good&base&~accept).sum()),reopened=int((~base&accept).sum()),
                    shared_errors=int((u&base&same).sum()),shared_prevented=int((u&base&same&~accept).sum()),
                    three_errors=int((u&base&agreement).sum()),
                    three_prevented=int((u&base&agreement&~accept).sum()),
                    internal_matches=int((u&base&(pred==j)).sum()),
                    all_errors=int((u&base&agreement&(pred==j)).sum()),
                    all_prevented=int((u&base&agreement&(pred==j)&~accept).sum())))
    return rows


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
