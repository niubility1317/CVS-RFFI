"""Read-only, post-score diagnostics for the R88 WiSig continual development series."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.osr.score import ranking,weights
from experiments.pamf_phase2_practical.io import read,require


def calculate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    final=read(root/'summary/status.json')
    require(final['complete'] and final['costs']['practical']['module']=='R88/neighbor',
            'Needs completed R88 development score')
    base='20261226-phase2-osr-continual-wisig-s2026092701-r'
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([r['id'] for r in truth['queries']])
    y=np.array([r['y'] for r in truth['queries']])
    days=np.array([r['day'] for r in truth['queries']])
    out=[]
    last=0
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        def get(path,key):
            with np.load(path/f'pred-{n}.npz',allow_pickle=False) as f:
                require(np.array_equal(f['ids'],ids) and f['names'].tolist()==truth['roster'][:n]
                        and str(f['split'])==sid,'Wrong paired records')
                if key=='y':
                    require(str(f['arm'])=='neighbor','Not R88 neighbor')
                    return f[key]
                return dict(zip(f['arms'].tolist(),f['score'].T,strict=True))
        pred=get(runs/cfg['classifier_ref']/'practical','y')
        result=get(root/'osr','score')
        ref=get(runs/(base+'67')/'osr','score')['exact_offset']
        prev=get(runs/(base+'70')/'osr','score')['predictive_held']
        if 'shared_marginal' in result:
            require(np.array_equal(result['shared_marginal']>=0,prev>=0)
                    and np.allclose(result['shared_marginal'],prev,rtol=0.,atol=1e-9),
                    'Shared control differs from R70')
        if 'exact_offset' in result:
            require(np.array_equal(result['exact_offset']>=0,ref>=0),
                    'Recomputed R67 decisions have changed')
        check={'R67':ref,'R70':prev,**result}
        for label,day in [('all',np.ones(len(y),bool))]+[(str(d),days==d) for d in np.unique(days)]:
            fixed=day&(y>=26)
            known=day&(y<n)
            old=day&(y<6)
            batch=day&(y>=last)&(y<n)
            future=day&(y>=n)&(y<26)
            hit=pred==y
            def auc(score,a,b):
                return ranking(score,weights(y,a),weights(y,b),hit)['auc']
            for name,score in check.items():
                yes=score>=0
                count=lambda x:int(x.sum())
                out.append(dict(n=n,day=label,arm=name,
                   old_fixed_auc=auc(score,old,fixed),known_fixed_auc=auc(score,known,fixed),
                   batch_fixed_auc=auc(score,batch,fixed),old_future_auc=auc(score,old,future),
                   fixed_accept=count(fixed&yes),fixed_n=count(fixed),batch_n=count(batch),
                   batch_correct=count(batch&hit&yes),batch_blocked=count(batch&hit&~yes),
                   old_blocked=count(old&hit&~yes),old_correct=count(old&hit&yes),
                   correct_gain=count(known&hit&yes&(ref<0)),correct_loss=count(known&hit&~yes&(ref>=0)),
                   fixed_added=count(fixed&yes&(ref<0)),fixed_removed=count(fixed&~yes&(ref>=0))))
        last=n
    return out


if __name__=='__main__':
    print(json.dumps(calculate(read(sys.argv[1])),allow_nan=False))
