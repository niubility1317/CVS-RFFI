"""Decompose the sign and one-unit influence limit of the cross-field agreement score."""
from pathlib import Path
import sys
import json
import numpy as np
from scipy.special import softmax
from experiments.pamf_phase2_practical.io import read, require


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    run=runs/cfg['run_id']
    require(read(run/'summary/status.json')['complete'],'Need complete scores')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([v['id'] for v in truth['queries']])
    y=np.array([v['y'] for v in truth['queries']])
    rows=[]
    fixed_history=np.ones(len(y),bool)
    for n in cfg['stages']:
        with np.load(run/'osr'/f'pred-{n}.npz') as f, \
             np.load(runs/'20261226-phase2-osr-continual-wisig-s2026092701-r76'/'osr'/f'pred-{n}.npz') as previous, \
             np.load(run/'osr'/f'state-{n}.npz') as model, \
             np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as nom:
            require(all(np.array_equal(a['ids'],ids) for a in (f,previous,nom)),'Physical order changed')
            s=f['score']
            h=f['evidence'][:,n:2*n]
            field=f['predictive'][:,2]*model[f'field_{n}'][2,2]
            a,b=previous['predictive'].argmax(2).T
            both=(a==b)&(previous['score'][:,7]>=0)
            hit=nom['y']==y
        fixed_history&=(s[:,4]>=0)
        r=softmax(h,axis=1)
        t=softmax(field,axis=1)
        lead=field.argmax(1)
        alignment=n*(r*t).sum(1)
        change=s[:,7]-s[:,4]
        require(np.allclose(change,(alignment-1)/(alignment+1)),'Wrong agreement score')
        for name,role in [('known_hit',hit),('fixed',y>=26),('persistent',(y>=26)&fixed_history),
                          ('double_known',both&hit),('double_unknown',both&(y>=n))]:
            for key,m in [('all',role),('same',role&(lead==a)),('different',role&(lead!=a))]:
                count=lambda v:int((m&v).sum())
                avg=lambda v:float(v[m].mean()) if m.any() else None
                rows.append(dict(n=n,group=name,subset=key,records=int(m.sum()),
                     baseline=count(s[:,4]>=0),accepted=count(s[:,7]>=0),
                     fixed_high=count(s[:,4]>=1),fixed_low=count(s[:,4]<=-1),
                     positive=count(change>0),negative=count(change<0),
                     negative_cannot_flip=count((change<0)&(s[:,4]>=1)),
                     aligned_to_baseline=count(lead==h.argmax(1)),
                     neg_active=count((change<0)&(s[:,4]>=0)&(s[:,4]<1)),
                     closed=count((s[:,4]>=0)&(s[:,7]<0)),opened=count((s[:,4]<0)&(s[:,7]>=0)),
                     change_mean=avg(change),margin_mean=avg(s[:,4]),alignment_mean=avg(alignment)))
    return rows


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
