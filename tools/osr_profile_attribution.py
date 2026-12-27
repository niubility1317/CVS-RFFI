"""At scoring only, distinguish input disagreement from the one-unit correction cap."""
from pathlib import Path
import sys
import json
import numpy as np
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
             np.load(runs/cfg['branch_ref']/'osr'/f'pred-{n}.npz') as ref, \
             np.load(run/'osr'/f'state-{n}.npz') as model, \
             np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as nom:
            require(all(np.array_equal(a['ids'],ids) for a in (f,previous,nom,ref)),'Physical order changed')
            s=f['score']
            h=f['evidence'][:,n:2*n]
            field=f['predictive'][:,2]*model[f'field_{n}'][2,2]
            a,b=previous['predictive'].argmax(2).T
            both=(a==b)&(previous['score'][:,7]>=0)
            require(np.array_equal(f['names'],ref['names']) and np.array_equal(f['names'],previous['names']) and
                    np.array_equal(f['names'],nom['names']) and np.allclose(s[:,5],ref['score'][:,7]) and
                    np.array_equal(s[:,5]>=0,ref['score'][:,7]>=0),'R78 control or device order changed')
            hit=nom['y']==y
        fixed_history&=(s[:,4]>=0)
        base,full,cap,linear=s[:,4:].T
        require(np.all(linear<=cap) and np.all(cap<=base),'Unexpected decision reversal')
        gap=h.max(1)+field.max(1)-(h+field).max(1)
        require(np.allclose(base-linear,gap/2) and np.allclose(base-cap,np.tanh(gap/2)),
                'Peak deficit formula mismatch')
        same=(field.argmax(1)==a)
        for name,role in [('known_hit',hit),('unknown',y>=n),('fixed',y>=26),
                          ('persistent',(y>=26)&fixed_history),
                          ('double_known',both&hit),('double_unknown',both&(y>=n))]:
            for key,m in [('all',role),('same',role&same),('different',role&~same)]:
                count=lambda v:int((m&v).sum())
                rows.append(dict(n=n,group=name,subset=key,records=int(m.sum()),
                    baseline=count(base>=0),full=count(full>=0),capped=count(cap>=0),linear=count(linear>=0),
                    common_peak=count(linear==base),different_peak=count(linear<base),
                    closed_cap=count((base>=0)&(cap<0)),closed_linear=count((base>=0)&(linear<0)),
                    extra=count((cap>=0)&(linear<0)),high=count(base>=1),closed_high=count((base>=1)&(linear<0)),
                    common_accepted=count((linear==base)&(base>=0)),
                    fixed_missed=count((base>=0)&(full>=0)&(linear<0)),
                    positive_closed=count((base>=0)&(full>base)&(linear<0))))
    return rows


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
