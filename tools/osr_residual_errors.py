"""Post-score attribution of common baseline errors by device, date, quality quartile and nomination."""
import sys
from pathlib import Path
import json
import numpy as np
from experiments.pamf_phase2_practical.io import read,require


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    prefix,last=cfg['run_id'].rsplit('-r',1)
    require(int(last)>=116,'Need the frozen quality comparisons')
    roots=[runs/(prefix+'-r'+str(i)) for i in (114,115,116)]
    for root in roots:
        status=read(root/'summary/status.json')
        require(status['complete'] and status['classifier_ref']==cfg['classifier_ref'],'Unmatched episodes')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids,y,days=[np.array([r[key] for r in truth['queries']]) for key in ('id','y','day')]
    target=runs/cfg['run_id']
    status=read(target/'summary/status.json')
    require(status['complete'] and status['classifier_ref']==cfg['classifier_ref'],'Incomplete candidate')
    names=truth['roster']
    out=[]
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        def align(f):
            require(str(f['split'])==sid and f['names'].tolist()==truth['roster'][:n]
                    and np.array_equal(f['ids'],ids),'Different R88 panel')
        with np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as h:
            align(h)
            require(str(h['arm'])=='neighbor','R88 required')
            pred=h['y']
        hit=pred==y
        scores=[]
        for i,root in enumerate(roots):
            with np.load(root/'osr'/f'pred-{n}.npz') as f:
                align(f)
                s=f['score']
                if i==0:
                    controls=s[:,4:6]
                    t=f['predictive'][:,6,0]
                require(np.isfinite(s).all() and np.allclose(s[:,4:6],controls,atol=1.e-9,rtol=1.e-9)
                        and np.array_equal(s[:,4:6]>=0,controls>=0)
                        and np.array_equal(f['predictive'][:,6,0],t),'Different controls or observations')
                scores.append(s[:,6:])
        with np.load(roots[-1]/'osr'/f'state-{n}.npz') as state:
            bins=np.searchsorted(state[f'levels_{n}'][3:],t,side='right')
        with np.load(target/'osr'/f'pred-{n}.npz') as cur:
            align(cur)
            require(np.allclose(cur['score'][:,4:6],controls,atol=1.e-9,rtol=1.e-9) and
                    np.array_equal(cur['score'][:,4:6]>=0,controls>=0),'Changed controls')
            new=cur['score'][:,-2:]>=0
            arms=cur['arms'][-2:].tolist()
        base=np.column_stack([controls,*scores])
        missed=hit&(base.max(1)<0)
        accepted=(y>=n)&(base.min(1)>=0)
        all_hit=hit&(base.min(1)>=0)
        all_reject=(y>=n)&(base.max(1)<0)
        for day in ('all',*np.unique(days)):
            time=days==day if day!='all' else np.ones(len(y),bool)
            for level in range(5):
                use=time if level==0 else time&(bins==level-1)
                for role,label,eligible,common,other in [
                    ('hit',y,hit,missed,all_hit),
                    ('unknown',y,y>=n,accepted,all_reject),
                    ('pair',y*n+pred,y>=n,accepted,all_reject)]:
                    for i in np.unique(label[eligible&use]):
                        mask=(label==i)&eligible&use
                        tx,win=divmod(int(i),n) if role=='pair' else (int(i),None)
                        for j,arm in enumerate(arms):
                            better=new[:,j] if role=='hit' else ~new[:,j]
                            out.append(dict(n=n,day=day,quality=level,role=role,tx=names[tx],
                                nominee=names[win] if win is not None else '',arm=arm,
                                count=int(mask.sum()),common_error=int((mask&common).sum()),
                                common_good=int((mask&other).sum()),recovered=int((mask&common&better).sum()),
                                harmed=int((mask&other&~better).sum()),candidate_error=int((mask&~better).sum())))
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
