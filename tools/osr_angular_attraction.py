"""Compare attraction measured from unrelated enrollment devices and held-out queries."""
from pathlib import Path
import json
import sys
import numpy as np
from experiments.osr.angular_depth import Membership,responses
from experiments.pamf_phase2_practical.io import read,require


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    require(read(root/'summary/status.json')['complete'],'Only after independent scoring')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([v['id'] for v in truth['queries']])
    y=np.array([v['y'] for v in truth['queries']])
    rows=[]
    for n in cfg['stages']:
        K=Membership.load(root/'osr'/f'state-{n}.npz').gate.gram
        u=responses(K,K,K.diagonal(axis1=1,axis2=2),5)[:,2:].mean(1).reshape(n,5,n).mean(1)
        other=np.sum(np.where(np.eye(n,dtype=bool),0.,u),axis=0)/(n-1)
        i,j=np.triu_indices(5,1)
        g=5*np.arange(n)[:,None]
        spread=(K[:,g+i,g+i]+K[:,g+j,g+j]-2.*K[:,g+i,g+j]).mean((0,2))
        with np.load(root/'osr'/f'pred-{n}.npz') as f:
            require(np.array_equal(ids,f['ids']) and f['names'].tolist()==truth['roster'][:n],'Changed roster')
            z=f['predictive'][:,2:].mean(1)
            accept=f['score'][:,7]>=0
        top=z.argmax(1)
        deg=lambda x:float(60.+np.rad2deg(np.mean(x)))
        for c in range(n):
            k=y==c
            unk=y>=n
            rows.append(dict(n=n,tx=truth['roster'][c],dispersion=float(spread[c]),
                unrelated=deg(other[c]),unknown=deg(z[unk,c]),genuine=deg(z[k,c]),
                top_known=int((k&(top==c)).sum()),top_unknown=int((unk&(top==c)).sum()),
                false_accepted=int((unk&(top==c)&accept).sum())))
    return rows


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
