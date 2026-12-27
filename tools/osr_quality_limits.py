"""Quality-stratified post-score limits. No thresholds, per-query data or decisions exported."""
import sys
from pathlib import Path
import json
import numpy as np
from experiments.pamf_phase2_practical.io import read,require
from experiments.osr.score import weights,ranking


def budget_ceiling(scores,known,reward,partition,budget):
    """Maximum number of retained rewards at this FAR budget over monotone rules by bin."""
    total=np.zeros(budget+1,dtype=int)
    for label in np.unique(partition):
        cell=partition==label
        order=np.argsort(-scores[cell],kind='stable')
        last=np.r_[np.diff(scores[cell][order])!=0,True]
        costs=np.r_[0,np.cumsum((~known[cell])[order])[last]]
        counts=np.r_[0,np.cumsum(reward[cell][order])[last]]
        gain=counts[np.searchsorted(costs,np.arange(budget+1),side='right')-1]
        total=np.array([np.max(gain[:j+1]+total[j::-1]) for j in range(budget+1)])
    return int(total[-1])


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    require(read(root/'summary/status.json')['complete'],'Complete scoring required')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids,y,days=[np.array([r[k] for r in truth['queries']]) for k in ('id','y','day')]
    out=[]
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        with np.load(root/'osr'/f'pred-{n}.npz') as g,np.load(root/'osr'/f'state-{n}.npz') as st, \
             np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as h:
            require(str(h['arm'])=='neighbor' and all(np.array_equal(v['ids'],ids) and str(v['split'])==sid
                    and v['names'].tolist()==truth['roster'][:n] for v in (g,h)),'Unmatched R88 panel')
            hit=h['y']==y
            scores,arms=g['score'],g['arms'].tolist()
            t=g['predictive'][:,6,0]
            bins=np.searchsorted(st[f'levels_{n}'][3:],t,side='right')
        for day in ['all',*np.unique(days)]:
            use=days==day if day!='all' else np.ones(len(y),bool)
            require(len(np.unique(np.bincount(y[use])))==1,'Whole TXs must have the same count')
            known=(y<n)&use
            unknown=(y>=n)&use
            k,u=weights(y,known),weights(y,unknown)
            same=bins[known,None]==bins[None,unknown]
            w=k[known,None]*u[None,unknown]
            mass=float(w[same].sum())
            budget=int(unknown.sum())//10
            for j in range(4,8):
                s=scores[:,j]
                d=s[known,None]-s[None,unknown]
                wins=w*((d>0)+.5*(d==0))
                within=float(wins[same].sum())
                across=float(wins[~same].sum())
                require(abs(within+across-ranking(s,k,u,hit)['auc'])<1.e-10,'AUROC decomposition mismatch')
                def ceiling(reward,four):
                    parts=bins if four else np.zeros(len(y),int)
                    return budget_ceiling(s[use],known[use],reward[use],parts[use],budget)
                out.append(dict(n=n,day=day,arm=arms[j],same_mass=mass,
                    within=within,across=across,auc=within+across,unknown_budget=budget,
                    correct_required=int(hit[use].sum())-int(known.sum())//50,
                    correct_one=ceiling(hit,False),correct_four=ceiling(hit,True),
                    known_required=int(known.sum())-int(known.sum())//10,
                    known_one=ceiling(known,False),known_four=ceiling(known,True)))
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
