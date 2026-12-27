"""Decompose post-score rejections by nomination age and actual registration cohort."""
from pathlib import Path
import sys
import json
import numpy as np
from experiments.osr.score import ranking,weights
from experiments.pamf_phase2_practical.io import read,require


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    run=runs/cfg['run_id']
    status=read(run/'summary/status.json')
    require(status['complete'] and status['candidate_conditioned'],'Only after named scoring')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    y=np.array([r['y'] for r in truth['queries']])
    ids=np.array([r['id'] for r in truth['queries']])
    days=np.array([r['day'] for r in truth['queries']])
    out=[]
    for last,n,sid in zip(cfg['stages'][:-1],cfg['stages'][1:],cfg['splits'][1:],strict=True):
        with np.load(run/'osr'/f'pred-{n}.npz') as f, \
             np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as head:
            require(all(str(r['split'])==sid and r['names'].tolist()==truth['roster'][:n]
                        and np.array_equal(r['ids'],ids) for r in (f,head)) and str(head['arm'])=='neighbor',
                    'Need aligned R88 nominations')
            pred=head['y']
            scores=f['score'][:,5:]
            arms=f['arms'][5:]
        for day in ('all',*np.unique(days)):
            m=days==day if day!='all' else np.ones(len(y),bool)
            for age,pick in [('old',pred<last),('new',pred>=last)]:
                x=m&pick
                hit=x&(pred==y)
                wrong=x&(pred!=y)&(y<n)
                fixed=x&(y>=cfg['stages'][-1])
                for name,s in zip(arms,scores.T,strict=True):
                    ok=s>=0
                    before=scores[:,0]>=0
                    def auc(z):
                        return ranking(z,weights(y,hit),weights(y,fixed),hit)['auc']
                    r=dict(n=n,day=day,age=age,arm=name,conditional_auc=auc(s),increment_auc=auc(s-scores[:,0]))
                    for key,mask in (('hit',hit),('wrong',wrong),('permanent',fixed)):
                        r[key]=int(mask.sum())
                        r[key+'_kept']=int((ok&mask).sum())
                        r[key+'_open']=int((ok&~before&mask).sum())
                        r[key+'_close']=int((~ok&before&mask).sum())
                    out.append(r)
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
