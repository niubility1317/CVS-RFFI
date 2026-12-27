"""Score-side measurement of each pre-decision physical response at the frozen R88 name."""
import json
import sys
from pathlib import Path
import numpy as np
from experiments.osr.score import ranking,weights
from experiments.pamf_phase2_practical.io import read,require


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    run=runs/cfg['run_id']
    status=read(run/'summary/status.json')
    require(status['complete'] and status['candidate_conditioned'],'Only after complete scoring')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids,y,days,scenes=[np.array([r[k] for r in truth['queries']]) for k in ('id','y','day','scene')]
    groups={'all':np.ones(len(y),bool)}
    for column in (days,scenes):
        groups.update({str(v):column==v for v in np.unique(column)})
    out=[]
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        with np.load(run/'osr'/f'pred-{n}.npz') as f, \
             np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as head, \
             np.load(runs/cfg['branch_ref']/'osr'/f'pred-{n}.npz') as ref:
            require(all(str(r['split'])==sid and r['names'].tolist()==truth['roster'][:n]
                        and np.array_equal(r['ids'],ids) for r in (f,head,ref)) and str(head['arm'])=='neighbor',
                    'Unpaired R88 nominations or R87 fields')
            pred=head['y']
            z=f['predictive']
            require(np.allclose(z[:,:6],ref['predictive'],rtol=1.e-9,atol=1.e-9),'Changed original six fields')
            require(z.shape==(len(y),8,n) and np.isfinite(z).all(),'Expected two new physical fields')
            arms=f['arms'][-2:].tolist()
        hit=pred==y
        for group,mask in groups.items():
            k,u=weights(y,mask&(y<n)),weights(y,mask&(y>=n))
            for name,field in zip(['spectrum','pamf',*arms],z[:,[0,1,6,7]].transpose(1,0,2),strict=True):
                s=field[np.arange(len(y)),pred]
                def auc(w):
                    return ranking(s,w/w.sum(),u,hit)['auc'] if w.sum() else None
                out.append(dict(n=n,subset=group,field=name,known=int((k>0).sum()),unknown=int((u>0).sum()),
                                auc=auc(k),hit_auc=auc(k*hit),miss_auc=auc(k*~hit),
                                peak_auc=ranking(field.max(1),k,u,hit)['auc'],
                                mean_hit=float(k@(s*hit)/(k@hit)) if k@hit else None,
                                mean_unknown=float(u@s)))
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
