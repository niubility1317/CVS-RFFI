"""Paired deletion of one whole unknown device at the same nominal rejection budget."""
from pathlib import Path
import json
import sys
import numpy as np
from tools.osr_equal_error_budget import crossing
from experiments.pamf_phase2_practical.io import read,require


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    status=read(root/'summary/status.json')
    require(status['complete'] and (status['primary']=='align_joint' or status.get('candidate_conditioned')),'Scores required')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([q['id'] for q in truth['queries']])
    y=np.array([q['y'] for q in truth['queries']])
    days=np.array([q['day'] for q in truth['queries']])
    n=26
    with np.load(root/'osr'/'pred-26.npz') as f, \
         np.load(runs/'20261226-phase2-osr-continual-wisig-s2026092701-r76'/'osr'/'pred-26.npz') as base, \
         np.load(runs/cfg['classifier_ref']/'practical'/'pred-26.npz') as head:
        require(all(np.array_equal(g['ids'],ids) and g['names'].tolist()==truth['roster'][:n]
                    for g in (f,base,head)),'Unpaired observations')
        pred=head['y']
        values=dict(r76=base['score'][:,7],**dict(zip(f['arms'].tolist()[5:],f['score'][:,5:].T,strict=True)))
    out=[]
    for day in ['all',*np.unique(days)]:
        sel=days==day if day!='all' else np.ones(len(y),bool)
        for u in [None,*np.unique(y[y>=n])]:
            keep=sel if u is None else sel&(y!=u)
            budget=int((keep&(y>=n)).sum())//10
            for arm,x in values.items():
                out.append(dict(day=day,omitted='none' if u is None else truth['roster'][u],arm=arm,
                    budget=budget,**crossing(x[keep],y[keep],pred[keep],n,budget)))
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
