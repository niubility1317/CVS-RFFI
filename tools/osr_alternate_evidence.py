"""After independent scoring, quantify alternative identities without changing any nomination."""
import sys
from pathlib import Path
import json
import numpy as np
from scipy.special import logsumexp
from experiments.osr.score import weights,ranking
from experiments.pamf_phase2_practical.io import read,require


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    run=runs/cfg['run_id']
    status=read(run/'summary/status.json')
    require(status['complete'] and status['candidate_conditioned'],'Scored named paths required')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([r['id'] for r in truth['queries']])
    y=np.array([r['y'] for r in truth['queries']])
    days=np.array([r['day'] for r in truth['queries']])
    out=[]
    rows=np.arange(len(y))
    last=0
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        with np.load(run/'osr'/f'choices-{n}.npz') as g,np.load(run/'osr'/f'pred-{n}.npz') as p, \
             np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as f:
            require(all(np.array_equal(r['ids'],ids) and str(r['split'])==sid and
                        r['names'].tolist()==truth['roster'][:n] for r in (g,p,f)) and
                    str(f['arm'])=='neighbor','Unmatched R88 tables')
            head=f['y']
            table=g['claims']
            arms=p['arms'][-table.shape[2]:]
            require(np.array_equal(p['score'][:,-len(arms):],table[rows,head]),'Unpaired nominations')
        for day in ('all',*np.unique(days)):
            sel=days==day if day!='all' else np.ones(len(y),bool)
            k,u=weights(y,sel&(y<n)),weights(y,sel&(y>=n))
            hit=y==head
            miss=sel&(y<n)&~hit
            def measure(s,subset):
                w=k*subset
                return ranking(s,w/w.sum(),u,hit)['auc'] if w.sum() else None
            for arm,field in zip(arms,table.transpose(2,0,1),strict=True):
                chosen=field[rows,head]
                masked=field.copy()
                masked[rows,head]=-np.inf
                alt=masked.max(1)
                mix=logsumexp(2.*masked,axis=1)-np.log(n-1)
                truth_score=field[rows[miss],y[miss]]
                order=(masked[miss]>=truth_score[:,None]).sum(1)
                out.append(dict(n=n,day=day,arm=arm,miss=int(miss.sum()),
                    top1=int((order==1).sum()),top3=int((order<=3).sum()),
                    true_open=int((truth_score>=0).sum()),true_above=int((truth_score>chosen[miss]).sum()),
                    hit_auc=measure(chosen,hit),miss_auc=measure(chosen,~hit),
                    alt_hit=measure(alt,hit),alt_miss=measure(alt,~hit),
                    mean_miss=measure(mix,~hit),max_all=measure(field.max(1),y<n),
                    max_miss=measure(field.max(1),~hit),
                    alt_new_miss=measure(alt,~hit&(y>=last)),alt_old_miss=measure(alt,~hit&(y<last)),
                    true_top1_open=int(((order==1)&(truth_score>=0)).sum())))
        last=n
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
