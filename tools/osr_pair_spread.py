"""Within-device variance along each center difference, computed from registration supports only."""
import json
import sys
from pathlib import Path
import numpy as np

from experiments.osr import named_projected as model


def directions(K,k):
    n=K.shape[1]//k
    center=K.mean(0).reshape(n,k,n,k).mean(3)
    residual=center-center.mean(1,keepdims=True)
    unit=model.Projected(K,k)
    a,b=np.triu_indices(n,1)
    dz=residual[:,:,a]-residual[:,:,b]
    contributions=(dz**2).sum(1)/(k-1)
    v=contributions.mean(0)
    if not np.allclose(unit.projected[a,b],v,rtol=1.e-8,atol=1.e-11):
        raise ValueError('Incorrect directional variance')
    own=(contributions[a,np.arange(len(a))]+contributions[b,np.arange(len(a))])/2.
    ex=(n*v-2.*own)/(n-2)
    return unit.sep[a,b],v,own,ex


def summary(state):
    K=state.gate.gram
    n=len(state.names)
    sep,v,own,ex=directions(K,5)
    if min(sep.min(),v.min(),ex.min())<=0.:
        raise ValueError('Degenerate registered pair')
    p=v/sep
    r=ex/sep
    # Unit variance stability after leaving out a position in each class.
    folds=[]
    for i in range(5):
        keep=np.delete(np.arange(5*n).reshape(n,5),i,axis=1).ravel()
        s,w,_,_=directions(K[:,keep][:,:,keep],4)
        folds.append(w/s)
    folds=np.stack(folds)
    rows=[]
    for j,(a,b) in enumerate(zip(*np.triu_indices(n,1),strict=True)):
        rows.append(dict(n=n,left=str(state.names[a]),right=str(state.names[b]),separation_sq=float(sep[j]),
            unit_variance=float(p[j]),other_variance=float(r[j]),self_share=float(2.*own[j]/(n*v[j])),
            others_ratio=float(ex[j]/v[j]),fold_min=float(folds[:,j].min()),fold_max=float(folds[:,j].max()),
            fold_cv=float(folds[:,j].std()/folds[:,j].mean())))
    return rows


if __name__=='__main__':
    folder=Path(sys.argv[1])
    out=[]
    for n in (6,11,16,26):
        out.extend(summary(model.Membership.load(folder/f'state-{n}.npz')))
    print(json.dumps(out,allow_nan=False))
