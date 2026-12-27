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
            fields=['spectrum','pamf','dc_power','dc_closure']
            if cfg['predictive_model']=='named_dc_split':
                old=runs/(cfg['run_id'].rsplit('-r',1)[0]+'-r104')
                with np.load(old/'osr'/f'pred-{n}.npz') as original:
                    require(str(original['split'])==sid and np.array_equal(original['ids'],ids)
                            and original['names'].tolist()==truth['roster'][:n]
                            and np.allclose(z[:,:8],original['predictive'],rtol=1.e-9,atol=1.e-9)
                            and np.allclose(f['score'][:,:7],original['score'][:,[0,1,2,3,4,5,7]],rtol=1.e-9,atol=1.e-9)
                            and np.array_equal(f['score'][:,:7]>=0,original['score'][:,[0,1,2,3,4,5,7]]>=0),
                            'Unpaired R104 fields or decision controls')
                fields.extend(('split_power','split_closure'))
            if cfg['predictive_model']=='named_hull':
                old=runs/(cfg['run_id'].rsplit('-r',1)[0]+'-r99')
                with np.load(old/'osr'/f'pred-{n}.npz') as original:
                    require(str(original['split'])==sid and np.array_equal(original['ids'],ids)
                            and original['names'].tolist()==truth['roster'][:n]
                            and np.allclose(f['score'][:,:6],original['score'][:,[0,1,2,3,4,7]],rtol=1.e-9,atol=1.e-9)
                            and np.array_equal(f['score'][:,:6]>=0,original['score'][:,[0,1,2,3,4,7]]>=0),
                            'Unpaired R99 decision controls')
                require(z.shape==(len(y),8,n) and np.all(z[:,7]>=z[:,6]-1.e-10),'Infeasible hull scores')
                z=np.concatenate((z,(z[:,7]-z[:,6])[:,None]),axis=1)
                fields=['spectrum','pamf','hull_mean','hull_joint','hull_gain']
            require(z.shape==(len(y),4+len(fields),n) and np.isfinite(z).all(),'Unexpected physical fields')
        hit=pred==y
        for group,mask in groups.items():
            k,u=weights(y,mask&(y<n)),weights(y,mask&(y>=n))
            for name,field in zip(fields,z[:,[0,1,*range(6,z.shape[1])]].transpose(1,0,2),strict=True):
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
