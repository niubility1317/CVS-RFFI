"""Aggregate comparison against the archived R73 outcome. Called after scoring only."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import softmax

from experiments.osr.score import weights,ranking
from experiments.pamf_phase2_practical.io import read,require


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    run=runs/cfg['run_id']
    require(read(run/'summary/status.json')['complete'],'Incomplete independent score')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([q['id'] for q in truth['queries']])
    days=np.array([q['day'] for q in truth['queries']])
    y=np.array([q['y'] for q in truth['queries']])
    rows=[]
    last=0
    for n in cfg['stages']:
        with np.load(run/'osr'/f'pred-{n}.npz') as f, \
             np.load(runs/cfg['branch_ref']/'osr'/f'pred-{n}.npz') as r, \
             np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as c:
            require(all(np.array_equal(ids,a['ids']) for a in (f,r,c)),'Mismatched records')
            s=f['score']
            p=softmax(f['evidence'][:,n:2*n],axis=1)[:,last:].sum(1)
            hit=c['y']==y
            before=r['score'][:,7]
            require(np.array_equal(before>=0,s[:,5]>=0) and np.allclose(before,s[:,5],atol=1.e-9,rtol=0.),
                    'Not the frozen R73 comparison')
            if not last:
                require(np.array_equal(s[:,4:],np.repeat(before[:,None],4,axis=1)),'Unexpected initial delta')
                last=n
                continue
        v=s[:,6]-s[:,4]
        signed=s[:,7]-s[:,4]
        require(np.allclose(signed,np.where(v<0,1-p,p)*v) and
                np.allclose(signed[v>=0],(s[:,5]-s[:,4])[v>=0]),'Inconsistent sign protection')
        for day in ('all',*np.unique(days)):
            m=days==day if day!='all' else np.ones(len(y),bool)
            batch=m&(y>=last)&(y<n)
            fixed=m&(y>=26)
            past=m&(y<last)
            for j,key in enumerate(('product','unweighted','signed')):
                current=s[:,5+j]
                delta=current-s[:,4]
                def auc(z,known):
                    return ranking(z,weights(y,known),weights(y,fixed),hit)['auc']
                gain=(current>=0)&(before<0)
                loss=(current<0)&(before>=0)
                def net(role):
                    return int((role&gain).sum())-int((role&loss).sum())
                rows.append(dict(n=n,day=str(day),arm=key,batch_auc=auc(delta,batch),
                    past_auc=auc(delta,past),batch_final=auc(current,batch),past_final=auc(current,past),
                    correct_batch=net(batch&hit),correct_past=net(past&hit),wrong_known=net(m&(y<n)&~hit),
                    fixed_accept=net(fixed),future_accept=net(m&(y>=n)&(y<26)),
                    batch_gain=int((batch&hit&gain).sum()),batch_loss=int((batch&hit&loss).sum()),
                    past_gain=int((past&hit&gain).sum()),past_loss=int((past&hit&loss).sum()),
                    sign_violations=int(((gain|loss)&m&(v>=0)).sum()) if key=='signed' else None))
        last=n
    return rows


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
