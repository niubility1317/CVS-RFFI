"""Read only completed truth-side diagnostics. No scores, labels or packet identifiers leave the scorer."""
import json
from pathlib import Path
import sys

import numpy as np
from osr_budget_pairs import read, analyze as within_row
from osr_budget_uncertainty import sample_weights

STAGES=(6,8,11,16,26)
RUNS={n:f'20261231-phase2-osr-pown54-wisig-s2026092701-r{n}' for n in (305,306,307)}
HISTORY='20261230-phase2-osr-budget-wisig-s2026092701-r287'
REFERENCE='20261226-phase2-osr-continual-wisig-s2026092701-r02'
ARMS={'R148':'held_utility','R120':'anchor_lr'}
SEED=2026123105
REPS=5000


def packet_row(root,meta,n,expected=None):
    with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as p:
        assert list(p['arms'])==meta['arms'] and len(set(p['ids']))==1728
        assert p['scores'].shape==(1728,len(p['arms'])) and np.isfinite(p['scores']).all()
        key=(tuple(p['ids']),tuple(p['names']),tuple(p['support_ids']),str(p['sid']))
        assert len(key[1])==n and len(key[2])==20*n and not set(key[0])&set(key[2])
        if expected is not None:
            assert key==expected
        values={a:(p['anchor' if a=='R120' else 'pred'],p['scores'][:,meta['arms'].index(v)])
                for a,v in ARMS.items()}
    return key,values


def harmonic(a,r):
    return np.divide(2*a*r,a+r,out=np.zeros_like(a),where=(a+r)>0)


def tx_draws(y,n,pred,score,w):
    """One row of w per bootstrap replicate, with fixed cohort totals across the five periods."""
    k=y<n
    correct=pred==y
    acc=score>=0
    wk,wu=w[:,:n]/n,w[:,n:]/(36-n)
    def rates(event):
        return np.bincount(y,weights=event,minlength=36)/48.
    a=wk@rates(acc&correct)[:n]
    b=wk@rates(correct)[:n]
    c=wk@rates(acc)[:n]
    r=wu@rates(~acc)[n:]
    wins=np.zeros((n,36-n))
    identity=np.zeros_like(wins)
    for j in range(n,36):
        negative=np.sort(score[y==j])
        superiority=(np.searchsorted(negative,score[k],side='left')+
                     np.searchsorted(negative,score[k],side='right'))/(2*len(negative))
        wins[:,j-n]=np.bincount(y[k],weights=superiority,minlength=n)/48
        identity[:,j-n]=np.bincount(y[k],weights=superiority*correct[k],minlength=n)/48
    return dict(A=a,B=b,C=c,W=c-a,R=r,loss=b-a,H=harmonic(a,r),
                auc=((wk@wins)*wu).sum(1),oscr=((wk@identity)*wu).sum(1))


def estimates(values):
    return {k:dict(value=float(v[0]),ci=np.quantile(v[1:],[.025,.975]).tolist()) for k,v in values.items()}


def paired(before,after):
    return estimates({k:after[k]-before[k] for k in before})


def compare(y,n,ref,new):
    p,s=ref
    q,t=new
    known=y<n
    a,b=s>=0,t>=0
    def changes(first,second):
        return dict(gained=int((~first&second).sum()),lost=int((first&~second).sum()),
                    net=int(second.sum()-first.sum()))
    both=known&(p==y)&(q==y)
    recovered=known&(p!=y)&(q==y)
    harmed=known&(p==y)&(q!=y)
    good=changes(known&a&(p==y),known&b&(q==y))
    naming=int((recovered&b).sum()-(harmed&a).sum())
    gate=int((both&b).sum()-(both&a).sum())
    assert naming+gate==good['net']
    return dict(changed_proposals=int(np.sum(p!=q)),changed_gates=int(np.sum(a!=b)),
                known_changed=int((known&(p!=q)).sum()),B=changes(known&(p==y),known&(q==y)),
                A=good,W=changes(known&a&(p!=y),known&b&(q!=y)),false=changes(~known&a,~known&b),
                newly_correct_and_accepted=int((recovered&b).sum()),
                previously_correct_and_accepted=int((harmed&a).sum()),
                joint_correct_count=int(both.sum()),naming_contribution=naming,gate_contribution=gate,
                max_margin_difference=float(np.max(abs(t-s))))


def analyze(runs):
    roots={n:runs/r for n,r in RUNS.items()}
    roots[287]=runs/HISTORY
    statuses={i:read(p/'summary/status.json') for i,p in roots.items()}
    for i,m in statuses.items():
        assert m['complete'] and m['predictions']==5 and m['queries']==1728
        assert m['primary']=='held_utility' and m['costs']['run']==roots[i].name
        assert m['capsule']==statuses[287]['capsule'] and m['split_ids']==statuses[287]['split_ids']
        if i!=287:
            assert (m['costs']['ground'],m['costs']['open_fraction'])=={
                305:('E50',0),306:('pOwn54',0),307:('pOwn54',.01)}[i]
    inputs={}
    labels=[]
    for n in STAGES:
        key,base=packet_row(roots[305],statuses[305],n)
        if labels:
            assert labels==list(key[0])
        labels=list(key[0])
        inputs[n]={i:packet_row(roots[i],statuses[i],n,key)[1] for i in (287,306,307)}
        inputs[n][305]=base
    # All 4 x 5 files are complete and paired before joining query truth.
    truth=read(runs/REFERENCE/'private/truth.json')
    idx={e['id']:e['y'] for e in truth['queries']}
    assert set(idx)==set(labels) and tuple(truth['roster'][:26])==key[1]
    y=np.array([idx[t] for t in labels])
    assert np.array_equal(np.bincount(y),np.full(36,48))
    metrics={i:{(r['arm'],r['n']):r for r in read(root/'summary/metrics.json')
                if r['subset']=='all'} for i,root in roots.items()}
    weights=np.vstack((np.ones(36),sample_weights(np.random.default_rng(SEED),REPS)))
    out=dict(seed=SEED,replicates=REPS,unit='TX, stratified by entry cohort; same weights in every paired stage',
             history={},paired=[],absolute=[],within={})
    for arm,name in ARMS.items():
        out['history'][arm]=[dict(n=n,**compare(y,n,inputs[n][287][arm],inputs[n][305][arm])) for n in STAGES]
        by={}
        for i in RUNS:
            rows=[]
            for n in STAGES:
                row=tx_draws(y,n,*inputs[n][i][arm],weights)
                exact=metrics[i][name,n]
                assert all(abs(v[0]-exact[k])<1.e-9 for k,v in row.items()),(arm,i,n)
                rows.append(row)
                by[i,n]=row
            by[i,0]={k:np.mean([row[k] for row in rows],axis=0) for k in rows[0]}
            out['absolute'].append(dict(method=arm,row=i,mean=estimates(by[i,0])))
        for ref,new in ((305,307),(305,306),(306,307)):
            for n in (*STAGES,0):
                shift=compare(y,n,inputs[n][ref][arm],inputs[n][new][arm]) if n else None
                out['paired'].append(dict(method=arm,before=ref,after=new,n=n,
                    delta=paired(by[ref,n],by[new,n]),changes=shift))
    for i in RUNS:
        out['within'][i]=within_row(roots[i],REFERENCE)
    return out


if __name__=='__main__':
    print(json.dumps(analyze(Path(sys.argv[1])),allow_nan=False))
