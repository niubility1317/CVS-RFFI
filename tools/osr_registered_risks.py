"""Post-score risks on identical records for old, incoming and never-enrolled TX."""
import json
from pathlib import Path
import sys

import numpy as np
from experiments.osr.score import ranking,weights
from experiments.pamf_phase2_practical.io import read,require


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    run=runs/cfg['run_id']
    state=read(run/'summary/status.json')
    require(state['complete'] and state['costs']['practical']['module']=='R88/neighbor',
            'Requires completed R88 evaluation')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([q['id'] for q in truth['queries']])
    days=np.array([q['day'] for q in truth['queries']])
    y=np.array([q['y'] for q in truth['queries']])
    prev,always={},{}
    rows=[]
    last=0
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        def readout(folder,arm=None):
            with np.load(folder/f'pred-{n}.npz') as f:
                require(np.array_equal(f['ids'],ids) and str(f['split'])==sid
                        and f['names'].tolist()==truth['roster'][:n],'Mismatched prediction')
                if arm=='neighbor':
                    require(str(f['arm'])==arm,'Unknown readout')
                    return f['y']
                by_name=dict(zip(f['arms'].tolist(),f['score'].T,strict=True))
                return by_name if arm is None else by_name[arm]
        pred=readout(runs/cfg['classifier_ref']/'practical','neighbor')
        scores=readout(run/'osr')
        ref=readout(runs/'20261226-phase2-osr-continual-wisig-s2026092701-r74'/'osr','signed_gain')
        if 'signed_gain' in scores:
            require(np.array_equal(scores['signed_gain']>=0,ref>=0)
                    and np.allclose(scores['signed_gain'],ref,atol=1e-9,rtol=0.),
                    'The archived signed reference has changed')
        if 'signed_gain' not in scores:
            scores['signed_gain']=ref
        hit=pred==y
        for name,s in scores.items():
            accept=s>=0
            previous=prev.get(name,np.zeros_like(accept))
            persistent=always.get(name,np.ones_like(accept))&accept
            for day in ('all',*np.unique(days)):
                m=days==day if day!='all' else np.ones(len(y),bool)
                fixed=m&(y>=cfg['stages'][-1])
                past=m&(y<last)
                batch=m&(y>=last)&(y<n)
                count=lambda a:int(a.sum())
                def auc(value,sel):
                    return ranking(value,weights(y,sel),weights(y,fixed),hit)['auc']
                delta=s-scores['exact_offset']
                gain=accept&(ref<0)
                lost=~accept&(ref>=0)
                rows.append(dict(n=n,day=str(day),arm=name,batch_auc=auc(s,batch),past_auc=auc(s,past),
                    batch_adjustment=auc(delta,batch),past_adjustment=auc(delta,past),
                    batch_correct=count(batch&hit&accept),past_correct=count(past&hit&accept),
                    past_gained=count(past&hit&gain),past_lost=count(past&hit&lost),
                    batch_gained=count(batch&hit&gain),batch_lost=count(batch&hit&lost),
                    fixed=count(fixed&accept),prior_fixed=count(fixed&previous),
                    still_fixed=count(fixed&previous&accept),always_fixed=count(fixed&persistent),
                    newly_fixed=count(fixed&accept&~previous),closed_fixed=count(fixed&~accept&previous),
                    fixed_corrected=count(fixed&lost),fixed_harmed=count(fixed&gain),
                    batch_transition=count(batch&~previous&accept&hit) if last else None))
            prev[name]=accept
            always[name]=persistent
        last=n
    return rows


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
