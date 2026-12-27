"""Score-side change on the common errors of R67, R99, and both variants in R114 through R122."""
import sys
import json
from pathlib import Path
import numpy as np
from experiments.osr.score import weights,ranking
from experiments.pamf_phase2_practical.io import read,require


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    prefix,last=cfg['run_id'].rsplit('-r',1)
    require(int(last)>122,'Need a new verifier')
    target=runs/cfg['run_id']
    roots=[runs/(prefix+'-r'+str(v)) for v in range(114,123)]
    for root in [target,*roots]:
        status=read(root/'summary/status.json')
        require(status['complete'] and status['classifier_ref']==cfg['classifier_ref'] and
                status['candidate_conditioned'],'Need the same frozen head and completed scores')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids,y,days=[np.array([v[k] for v in truth['queries']]) for k in ('id','y','day')]
    names=truth['roster']
    idx=np.arange(len(y))
    persistent=y>=cfg['stages'][-1]
    out=[]
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        def align(v):
            require(v['names'].tolist()==names[:n] and np.array_equal(v['ids'],ids) and
                    str(v['split'])==sid,'Different scored panel')
        with np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as head:
            align(head)
            pred=head['y']
            require(str(head['arm'])=='neighbor','R88 required')
        with np.load(target/'osr'/f'pred-{n}.npz') as f:
            align(f)
            controls=f['score'][:,4:6]
            yes=f['score'][:,-2:]>=0
            extra=f['predictive'][idx,6:8,pred]
            arms=f['arms'][-2:].tolist()
        base=[controls]
        for root in roots:
            with np.load(root/'osr'/f'pred-{n}.npz') as f:
                align(f)
                require(np.allclose(f['score'][:,4:6],controls,atol=1.e-9,rtol=1.e-9) and
                        np.array_equal(f['score'][:,4:6]>=0,controls>=0),'Changed controls')
                base.append(f['score'][:,6:8])
        scores=np.column_stack(base)
        require(scores.shape==(len(ids),20) and np.isfinite(scores).all(),'Incomplete reference scores')
        opened=scores.min(1)>=0
        closed=scores.max(1)<0
        persistent=persistent&opened
        hit=y==pred
        unknown=y>=n
        groups=[('all','all',np.ones(len(y),bool))]
        groups.extend(('day',str(d),days==d) for d in np.unique(days))
        groups.extend(('tx',str(names[t]),y==t) for t in np.unique(y))
        for scope,key,mask in groups:
            count=lambda v:int((mask&v).sum())
            for j,arm in enumerate(arms):
                a=yes[:,j]
                def diagnostic(neg):
                    return ranking(extra[:,j],weights(y,mask&hit&closed),weights(y,mask&neg),hit)['auc']
                out.append(dict(n=n,arm=arm,scope=scope,key=key,missed=count(hit&closed),
                    recovered=count(hit&closed&a),kept=count(hit&opened),lost=count(hit&opened&~a),
                    confused=count(unknown&opened),prevented=count(unknown&opened&~a),
                    refused=count(unknown&closed),introduced=count(unknown&closed&a),
                    persistent=count(persistent),blocked_now=count(persistent&~a),
                    common_auc=diagnostic(unknown&opened),persistent_auc=diagnostic(persistent)))
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
