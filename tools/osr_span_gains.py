"""Truth-side paired analysis of score changes at each enrollment. No gate is refitted."""
from pathlib import Path
import json
import sys

import numpy as np
from experiments.osr.score import weights,ranking
from experiments.pamf_phase2_practical.io import read,require


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    run=runs/cfg['run_id']
    require(read(run/'summary/status.json')['complete'],'Predictions and scoring required')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([v['id'] for v in truth['queries']])
    y=np.array([v['y'] for v in truth['queries']])
    days=np.array([v['day'] for v in truth['queries']])
    out=[]
    previous=None
    for n in cfg['stages']:
        with np.load(run/'osr'/f'pred-{n}.npz') as f:
            require(np.array_equal(f['ids'],ids) and f['names'].tolist()==truth['roster'][:n],
                    'Unmatched evaluation outputs')
            names=['raw','restored','dual','R67','R72','calibrated_shift']
            s=f['score']
            current=np.column_stack((f['predictive'],s[:,4],s[:,7],s[:,7]-s[:,4]))
        if previous is not None:
            for day in ('all',*np.unique(days)):
                mask=days==day if day!='all' else np.ones(len(y),bool)
                batch=mask&(y>=last)&(y<n)
                fixed=mask&(y>=26)
                k,u=weights(y,batch),weights(y,fixed)
                for label,v,b in zip(names,current.T,previous.T,strict=True):
                    def auc(z):
                        return ranking(z,k,u,batch)['auc']
                    delta=v-b
                    individual=[ranking(delta,weights(y,batch&(y==i)),u,batch)['auc']
                                for i in range(last,n)]
                    out.append(dict(day=str(day),n=n,signal=label,before_auc=auc(b),
                           after_auc=auc(v),delta_auc=auc(delta),batch_delta=float(k@delta),
                           fixed_delta=float(u@delta),difference=float((k-u)@delta),
                           positive_devices=sum(a>.5 for a in individual),devices=n-last,
                           min_auc=min(individual),max_auc=max(individual)))
        previous,last=current,n
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
