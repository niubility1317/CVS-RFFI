"""Read only enrolled state. Compare intrinsic spread, same-device retrieval and class overlap."""
from pathlib import Path
import sys
import importlib
import json
import numpy as np


def describe(g,k):
    n=len(g)//k
    center=np.eye(len(g))-1./len(g)
    g=center@g@center
    groups=np.arange(n*k)//k
    a=g.diagonal()
    d=np.maximum(a[:,None]+a-2*g,0.)
    same=(groups[:,None]==groups)&~np.eye(len(g),dtype=bool)
    other=groups[:,None]!=groups
    within=d[same].mean()
    between=d[other].mean()
    total=np.sum(g*g)
    out=dict(effective_rank=float(g.trace()**2/total) if total>1.e-16 else 0.,
             within=float(within),between=float(between),ratio=float(within/max(between,1.e-12)))
    for key,fun in [('mean',np.mean),('nearest',np.min)]:
        scores=[]
        for j in range(k):
            active=np.arange(n*k)%k!=j
            distances=fun(d[~active][:,active].reshape(n,n,k-1),axis=2)
            scores.append((distances.argmin(1)==np.arange(n)).mean())
        out[key]=float(np.mean(scores))
    return out


def evaluate(module,folder):
    rows=[]
    for n in (6,11,16,26):
        model=module.Membership.load(folder/f'state-{n}.npz')
        banks=model.gate.gram
        fields=['band','pamf','early','late','anchor_amp','anchor_complex',*module.ARMS[-2:]]
        for name,g in zip(fields,banks,strict=True):
            for role,subset in [('all',g),('old',g[:30,:30]),('new',g[30:,30:])]:
                if len(subset):
                    rows.append(dict(n=n,role=role,field=name,devices=len(subset)//5,**describe(subset,5)))
    return rows


if __name__=='__main__':
    module=importlib.import_module('experiments.osr.'+sys.argv[1])
    print(json.dumps(evaluate(module,Path(sys.argv[2])),allow_nan=False))
