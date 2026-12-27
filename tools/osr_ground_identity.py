"""Independent post-score analysis. Keep old and previously unseen hardware separate."""
from pathlib import Path
import json
import sys
import numpy as np
from experiments.osr.score import weights,ranking
from experiments.pamf_phase2_practical.io import read,require


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    status=read(root/'summary/status.json')
    require(status['complete'] and status['classifier_ref']==cfg['classifier_ref'] and
            status['candidate_conditioned'],'Completed scoring required')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids,y,days=[np.array([r[k] for r in truth['queries']]) for k in ('id','y','day')]
    idx=np.arange(len(y))
    out=[]
    last=0
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        with np.load(root/'osr'/f'pred-{n}.npz') as f, \
             np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as head:
            require(all(str(x['split'])==sid and x['names'].tolist()==truth['roster'][:n]
                        and np.array_equal(ids,x['ids']) for x in (f,head)) and str(head['arm'])=='neighbor',
                    'R88 alignment error')
            pred=head['y']
            z=f['predictive']
            require(z.shape==(len(y),8,n) and np.isfinite(z).all(),'Expected six old plus two new responses')
            fields=['spectrum','pamf','early','late','amplitude','complex',*f['arms'][-2:].tolist()]
        for j,name in enumerate(fields):
            a=z[:,j]
            best=a.max(1)
            winners=a==best[:,None]
            exact=a[idx,np.minimum(y,n-1)]
            credit=(best==exact)/winners.sum(1)
            against=a[idx,pred]
            for day in ('all',*np.unique(days)):
                use=days==day if day!='all' else np.ones(len(ids),bool)
                u=weights(y,use&(y>=n))
                for role,r in [('known',y<n),('old',y<6),('new',(y>=6)&(y<n)),
                               ('incoming',(y>=last)&(y<n)),('history',(y>=6)&(y<last))]:
                    if not (use&r).any():
                        continue
                    k=weights(y,use&r)
                    def auc(s):
                        return ranking(s,k,u,y==pred)['auc']
                    true=best.copy()
                    true[r]=exact[r]
                    out.append(dict(n=n,day=day,field=name,role=role,count=int((r&use).sum()),
                                    r88_top1=float(k@(y==pred)),top1=float(k@credit),
                                    agree=float(k@(best==against)),peak_auc=auc(best),
                                    named_auc=auc(against),true_vs_max_auc=auc(true)))
        last=n
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
