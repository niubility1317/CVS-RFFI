"""Score-side measurement of each pre-decision physical response at the frozen R88 name."""
import json
import sys
from pathlib import Path
import numpy as np
from experiments.osr.score import ranking,weights
from experiments.pamf_phase2_practical.io import read,require


def evaluate(cfg,*,gap=False):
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
            if cfg['predictive_model'] in ('named_hull','named_neighbor','named_repeat','named_boundary','named_taper','named_radius','named_plane','named_projected','named_vote','named_sensitivity','named_ground'):
                old=runs/(cfg['run_id'].rsplit('-r',1)[0]+'-r99')
                with np.load(old/'osr'/f'pred-{n}.npz') as original:
                    require(str(original['split'])==sid and np.array_equal(original['ids'],ids)
                            and original['names'].tolist()==truth['roster'][:n]
                            and np.allclose(f['score'][:,:6],original['score'][:,[0,1,2,3,4,7]],rtol=1.e-9,atol=1.e-9)
                            and np.array_equal(f['score'][:,:6]>=0,original['score'][:,[0,1,2,3,4,7]]>=0),
                            'Unpaired R99 decision controls')
                if cfg['predictive_model']=='named_repeat':
                    require(z.shape==(len(y),11,n) and np.all(z[:,6:]==z[:,6:,:1]),
                            'Unexpected nomination-dependent agreement')
                    same,repeat,actual,mean,var=z[:,6:,0].T
                    scale=np.sqrt(var*(n*5-1.))
                    expected=np.divide(actual-mean,scale,out=np.zeros_like(actual),where=scale>1.e-12)
                    require(np.allclose(repeat,expected) and np.allclose(mean,-4.*same/(n*5-1.)),
                            'Unexpected partition moments')
                    fields=['spectrum','pamf','within_pair','repeat_pair','observed','null_mean','null_var']
                elif cfg['predictive_model']=='named_hull':
                    require(z.shape==(len(y),8,n) and np.all(z[:,7]>=z[:,6]-1.e-10),'Infeasible hull scores')
                    z=np.concatenate((z,(z[:,7]-z[:,6])[:,None]),axis=1)
                    fields=['spectrum','pamf','hull_mean','hull_joint','hull_gain']
                else:
                    fields=['spectrum','pamf',*f['arms'][-2:].tolist()]
            require(z.shape==(len(y),4+len(fields),n) and np.isfinite(z).all(),'Unexpected physical fields')
        hit=pred==y
        if gap:
            require(fields[-2:]==['free_packet','same_packet'],'Need matched and independent packet fields')
            pick=z[np.arange(len(y)),6:,pred]
            for group,mask in groups.items():
                for role,sel in [('hit',hit),('miss',(y<n)&~hit),('unknown',y>=n)]:
                    a,b=pick[mask&sel].T
                    if not len(a):
                        out.append(dict(n=n,subset=group,role=role,count=0,equal=0,joint_larger=0,
                                        correlation=None,abs_mean=None,abs_p90=None))
                        continue
                    corr=float(np.corrcoef(a,b)[0,1]) if len(a)>1 and np.std(a)>0 and np.std(b)>0 else None
                    out.append(dict(n=n,subset=group,role=role,count=len(a),
                        equal=int((a==b).sum()),joint_larger=int((b>a).sum()),correlation=corr,
                        abs_mean=float(abs(a-b).mean()),abs_p90=float(np.percentile(abs(a-b),90))))
            continue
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
    require(sys.argv[2:] in ([],['--gap']),'Unexpected arguments')
    print(json.dumps(evaluate(read(sys.argv[1]),gap=len(sys.argv)>2),allow_nan=False))
