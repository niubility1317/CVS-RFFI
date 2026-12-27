"""Truth-side bounds for changing the proposed name without changing any verification score."""
from pathlib import Path
import json
import sys
import numpy as np

from experiments.osr.score import ranking,weights
from experiments.pamf_phase2_practical.io import read,require


def bounds(z,y,pred,group):
    n=z.shape[1]
    rows=np.arange(len(y))
    known=y<n
    k,u=weights(y,group&known),weights(y,group&~known)
    actual=z[rows,pred]
    true=actual.copy()
    true[known]=z[rows[known],y[known]]
    top=z.max(1)
    low=z.min(1)
    optimistic=np.where(known,top,low)
    perfect=np.where(known,true,low)
    truth_curve=ranking(perfect,k,u,known)
    auc=lambda s:ranking(s,k,u,known)['auc']
    require(k.any() and u.any(),'Both populations required')
    impossible=group&known&(top<0)
    inevitable=group&~known&(low>=0)
    return dict(known=int((group&known).sum()),unknown=int((group&~known).sum()),
        actual_AUROC=auc(actual),true_name_AUROC=auc(true),best_pair_AUROC=auc(optimistic),
        perfect_best_AUROC=truth_curve['auc'],perfect_best_R_at_98=truth_curve['upper_R'],
        C=float(k@(actual>=0)),C_upper=float(k@(top>=0)),R=float(u@(actual<0)),R_upper=float(u@(low<0)),
        A=float(k@((actual>=0)&(y==pred))),A_upper=float(k@(true>=0)),
        no_name_pass=int(impossible.sum()),all_names_pass_unknown=int(inevitable.sum()),
        correct_rejected=int((group&(pred==y)&(actual<0)).sum()),
        no_name_pass_correct=int((impossible&(pred==y)).sum()),
        true_name_pass_missed=int((group&known&(pred!=y)&(true>=0)).sum()))


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    status=read(root/'summary/status.json')
    require(status['complete'] and status['classifier_ref']==cfg['classifier_ref']
            and status['candidate_conditioned'],'Requires completed named predictions and scoring')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids,y,day,scene=[np.array([v[k] for v in truth['queries']]) for k in ('id','y','day','scene')]
    groups={'all':np.ones(len(y),bool)}
    for values in (day,scene):
        groups.update({str(a):values==a for a in np.unique(values)})
    out=[]
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        with np.load(root/'osr'/f'choices-{n}.npz') as g, np.load(root/'osr'/f'pred-{n}.npz') as f, \
             np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as h:
            require(all(str(v['split'])==sid and np.array_equal(v['ids'],ids) and
                        v['names'].tolist()==truth['roster'][:n] for v in (g,f,h)) and
                    str(h['arm'])=='neighbor','Wrong R88 query panel')
            pred,table=h['y'],g['claims']
            require(table.shape==(len(y),n,3) and np.isfinite(table).all() and
                    np.array_equal(table[np.arange(len(y)),pred],f['score'][:,-3:]),'Unmatched named table')
            for i,arm in enumerate(f['arms'][-3:].tolist()):
                for key,group in groups.items():
                    out.append(dict(n=n,subset=key,arm=arm,**bounds(table[:,:,i],y,pred,group)))
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
