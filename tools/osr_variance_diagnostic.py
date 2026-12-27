"""Post-score decomposition of predictive misspecification. Never imported by inference."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr

from experiments.osr.moderated import Membership, blocks, moments, moderate
from experiments.osr.cycle_pair import cached_prefix
from experiments.pamf_phase2_practical.io import read,require


def calculate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    require(read(root/'summary/status.json')['complete'],'Requires completed independent score')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([v['id'] for v in truth['queries']])
    day=np.array([v['day'] for v in truth['queries']])
    y=np.array([v['y'] for v in truth['queries']])
    q=cached_prefix(runs/cfg['mirror_ref']/'prediction-input','query',ids)
    view_records=[]
    for n in cfg['stages']:
        state=Membership.load(root/'osr'/f'state-{n}.npz')
        require(list(state.names)==truth['roster'][:n],'Wrong gallery order')
        x=blocks(state.gate.x)
        center,raw,noise=moments(x)
        local,alpha=moderate(raw,noise)
        shared=raw.mean(0)
        require((shared>0).all(),'Degenerate support')
        for d in np.unique(day):
            packets=blocks(np.stack([q[(day==d)&(y==i)] for i in range(n)]))
            count=packets.shape[1]
            scatter=np.square(packets-packets.mean(1,keepdims=True)).sum((1,3))/(count-1)
            mismatch=np.square(packets.mean(1)-center).sum(-1)
            drift=mismatch-scatter/count-raw/5
            actual=np.square(packets-center[:,None]).sum(-1).mean(1)
            require(np.allclose(actual,scatter+raw/5+drift),'Bias identity mismatch')
            for k in range(len(alpha)):
                def mse(p,t):
                    return float(np.mean(np.square((p-t)/shared[k])))
                def rho(t):
                    return float(spearmanr(raw[:,k],t).statistic) if np.ptp(raw[:,k]) and np.ptp(t) else None
                r=raw[:,k]
                a,b=scatter[:,k],actual[:,k]
                view_records.append(dict(n=n,day=str(d),view=k,alpha=float(alpha[k]),
                      rho_scatter=rho(a),rho_distance=rho(b),
                      scatter_ratio=float(a.mean()/shared[k]),distance_ratio=float(b.mean()/shared[k]),
                      drift_ratio=float(drift[:,k].mean()/shared[k]),
                      scatter_shared=mse(shared[k],a),scatter_raw=mse(r,a),
                      scatter_local=mse(local[:,k],a),distance_shared=mse(1.2*shared[k],b),
                      distance_local=mse(1.2*local[:,k],b),distance_raw=mse(1.2*r,b)))
    return view_records


if __name__=='__main__':
    print(json.dumps(calculate(read(sys.argv[1])),allow_nan=False))
