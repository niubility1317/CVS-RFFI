"""Post-score operating envelopes at equal counts. No thresholds or packet IDs exported."""
import json
from pathlib import Path
import sys

import numpy as np
from experiments.pamf_phase2_practical.io import read,require


def crossing(x,y,pred,n,wanted):
    """Return the full range between adjacent unknown order statistics."""
    known=y<n
    unknown=~known
    if not 0<wanted<unknown.sum():
        raise ValueError('Expected interior false-accept budget')
    ordered=np.sort(x[unknown])[::-1]
    boundary,next_score=ordered[wanted-1:wanted+1]
    fraction=(wanted-int(((x>boundary)&unknown).sum()))/int(((x==boundary)&unknown).sum())
    accept=(x>boundary)+fraction*(x==boundary)
    upper=accept if next_score==boundary else (x>next_score)
    hit=known&(y==pred)
    return dict(accepted_lo=float(accept[known].sum()),accepted_hi=float(upper[known].sum()),
                correct_lo=float(accept[hit].sum()),correct_hi=float(upper[hit].sum()),
                count_at_boundary=int((x==boundary).sum()),interpolated=bool(next_score==boundary))


def calculate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    run=runs/cfg['run_id']
    require(read(run/'summary/status.json')['complete'],'Needs prior independent scoring')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([v['id'] for v in truth['queries']])
    y=np.array([v['y'] for v in truth['queries']])
    require(np.all(np.bincount(y)==48),'Counts assume same number of packets per device')
    out=[]
    for n in cfg['stages']:
        def load(folder):
            with np.load(folder/f'pred-{n}.npz') as f:
                require(np.array_equal(f['ids'],ids) and f['names'].tolist()==truth['roster'][:n],
                        'Wrong query or support order')
                if 'y' in f:
                    require(str(f['arm'])=='neighbor','Wrong R88 arm')
                    return f['y']
                return dict(zip(f['arms'].tolist(),f['score'].T,strict=True))
        pred=load(runs/cfg['classifier_ref']/'practical')
        scores=load(run/'osr')
        if 'signed_gain' not in scores:
            scores['signed_gain']=load(runs/'20261226-phase2-osr-continual-wisig-s2026092701-r74'/'osr')['signed_gain']
        known=y<n
        budgets={name:int(((s>=0)&~known).sum()) for name,s in scores.items()
                 if name in ('exact_offset','signed_gain','template_pairs','shared_pairs')}
        budgets['target_90']=int((~known).sum())//10
        for reference,limit in budgets.items():
            for name,x in scores.items():
                record=crossing(x,y,pred,n,limit)
                if name==reference:
                    observed=int((known&(pred==y)&(x>=0)).sum())
                    require(record['correct_lo']<=observed<=record['correct_hi'],'Actual point outside range')
                out.append(dict(n=n,arm=name,budget_from=reference,known=int(known.sum()),
                                unknown=int((~known).sum()),false_accept=limit,**record))
    return out


if __name__=='__main__':
    print(json.dumps(calculate(read(sys.argv[1])),allow_nan=False))
