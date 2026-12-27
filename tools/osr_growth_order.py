"""Attribute paired rank changes to the sign of the per-query adjustment after scoring."""
from pathlib import Path
import sys
import json
import numpy as np
from experiments.pamf_phase2_practical.io import read,require


def calculate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    require(read(root/'summary/status.json')['complete'],'Incomplete run')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([v['id'] for v in truth['queries']])
    y=np.array([v['y'] for v in truth['queries']])
    days=np.array([v['day'] for v in truth['queries']])
    out=[]
    for last,n in zip(cfg['stages'],cfg['stages'][1:]):
        with np.load(root/'osr'/f'pred-{n}.npz') as f,np.load(root/'osr'/f'state-{n}.npz') as state:
            require(np.array_equal(ids,f['ids']),'Different packets')
            rule=state[f'gain_{n}']
            raw=np.tanh(.5*(f['predictive']-rule[0])*rule[1])
            weighted=f['score'][:,5:]-f['score'][:,4:5]
        for day in ('all',*np.unique(days)):
            sel=days==day if day!='all' else np.ones(len(y),bool)
            a=sel&(y>=last)&(y<n)
            b=sel&(y>=26)
            for j,name in enumerate(['level','prefix','conditional']):
                def margin(z):
                    return np.sign(z[a,j,None]-z[None,b,j])
                begin,end=margin(raw),margin(weighted)
                change=(end-begin)/2.
                aa=raw[a,j,None]
                bb=raw[None,b,j]
                neg=(aa<0)&(bb<0)
                pos=(aa>0)&(bb>0)
                out.append(dict(n=n,day=str(day),arm=name,comparisons=change.size,
                    negative_batch=float((aa<0).mean()),negative_fixed=float((bb<0).mean()),
                    begin=float(.5+.5*begin.mean()),end=float(.5+.5*end.mean()),
                    negative_effect=float((change*neg).mean()),positive_effect=float((change*pos).mean()),
                    other_effect=float((change*~(neg|pos)).mean())))
    return out


if __name__=='__main__':
    print(json.dumps(calculate(read(sys.argv[1])),allow_nan=False))
