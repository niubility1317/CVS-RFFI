"""Score-side comparison of held enrollment and cross-day subband projection."""
from pathlib import Path as P
import numpy as np,json,sys
from experiments.osr.score import weights,ranking
from experiments.pamf_phase2_practical.io import read,require
from experiments.osr.band_span import episodes,grams,DEPTH

if __name__=='__main__':
    cfg=read(sys.argv[1])
    parent=P.cwd().parents[1]/'runs'
    root=parent/cfg['run_id']
    require(read(root/'summary/status.json')['complete'],'Predictions and scoring required')
    truth=read(parent/cfg['reference_run']/'private/truth.json')
    ids=np.array([v['id'] for v in truth['queries']])
    y=np.array([v['y'] for v in truth['queries']])
    days=np.array([v['day'] for v in truth['queries']])
    rows=[]
    last=0
    for n in cfg['stages']:
     with np.load(root/'osr'/f'pred-{n}.npz') as f, np.load(parent/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as head, np.load(root/'osr'/f'state-{n}.npz') as state, np.load(parent/'20261226-phase2-osr-continual-wisig-s2026092701-r67'/'osr'/f'pred-{n}.npz') as base:
      require(np.array_equal(f['ids'],ids) and np.array_equal(head['ids'],ids) and np.array_equal(base['ids'],ids),'Different order')
      score=f['score']
      old=base['score'][:,6]
      shift=f['predictive']
      hit=head['y']==y
      b=state['support'].reshape(-1,DEPTH,320)
      bank=grams(b,b)[0]
      calibration=list(episodes(bank))
      target=np.concatenate([np.arange(n)==i for i,_ in calibration])
      held=np.concatenate([z for _,z in calibration])
      for j,path in enumerate(('raw','restored','dual')):
       rule=state[f'band_{n}'][:,j]
       change=score[:,5+j]-score[:,4]
       require(np.allclose(change,np.tanh(.5*(shift[:,j]-rule[0])*rule[1])),'Changed band score')
       e=np.tanh(.5*(held[:,j]-rule[0])*rule[1])
       internal=ranking(e,(~target)/(~target).sum(),target/target.sum(),np.ones_like(target))['auc']
       for day in ('all',*np.unique(days)):
        sel=(days==day) if day!='all' else np.ones(len(y),bool)
        k=weights(y,sel&(y<n));u=weights(y,sel&(y>=n));fixed=weights(y,sel&(y>=26))
        def auc(a,b):
         return ranking(change,a,b,hit)['auc']
        rows.append(dict(n=n,path=path,day=str(day),center=float(rule[0]),slope=float(rule[1]),
                         max_control_error=float(abs(old-score[:,4]).max()),
                         control_flips=int(((old>=0)!=(score[:,4]>=0)).sum()),support_auc=internal,
                         auc=auc(k,u),fixed_auc=auc(k,fixed),correct_fixed=auc(k*hit/(k@hit),fixed),
                         old_fixed=auc(weights(y,sel&(y<6)),fixed),
                         batch_fixed=auc(weights(y,sel&(y>=last)&(y<n)),fixed),
                         known_correct_shift=float(k@(hit*change)/(k@hit)),
                         fixed_shift=float(fixed@change)))
     last=n
    print(json.dumps(rows,allow_nan=False))
