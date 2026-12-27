"""Leave-position-out comparison of registered single-packet directional features, without queries."""
from pathlib import Path
import json
import sys
import numpy as np
from experiments.osr import named_sensitivity as model


def folds(g,n):
    blocks=g.reshape(n,5,n,5)
    row=np.arange(n)
    by_role=[]
    for j in range(5):
        v=np.delete(blocks[:,j],j,axis=2)
        by_role.append(np.stack((v.mean(2),v.max(2))))
    for name,a in zip(('mean','nearest'),np.stack(by_role,axis=1),strict=True):
        win=a.max(2)
        truth=a[:,row,row]
        others=a[:,~np.eye(n,dtype=bool)].reshape(5,n,n-1)
        probability=(truth==win)/(a==win[:,:,None]).sum(2)
        gap=truth[:,:,None]-others
        yield dict(match=name,probes=5*n,accuracy=float(probability.mean()),
            better=float((gap>0).mean()+.5*(gap==0).mean()),margin=float((truth-others.max(2)).mean()))


def evaluate(folder):
    rows=[]
    for n in (6,11,16,26):
        state=model.Membership.load(folder/f'state-{n}.npz')
        x=state.gate.bank
        v=model.descriptors(x).reshape(2,n*5,2,model.WIDTH)*np.sqrt(14.)
        for arm,item in zip(model.ARMS[-2:],v,strict=True):
            group=[]
            for key,block in zip(('identity','time','frequency','pa','sig0','sig1','sig2'),
                                 np.split(item,np.cumsum(model.WIDTHS)[:-1],axis=2),strict=True):
                g=block.transpose(1,0,2)@block.transpose(1,2,0)
                group.append((key,g))
            group.append(('combined',np.mean([g for _,g in group],axis=0)))
            for key,g in group:
                for path,gram in [('raw',g[0]),('dura',g[1]),('both',g.mean(0))]:
                    for r in folds(gram,n):
                        rows.append(dict(n=n,arm=arm,field=key,path=path,**r))
    return rows


if __name__=='__main__':
    print(json.dumps(evaluate(Path(sys.argv[1])),allow_nan=False))
