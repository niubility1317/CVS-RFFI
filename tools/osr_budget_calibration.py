"""Aggregate three-state reliability, with fixed 1:1 role weights. Never fits an operating point."""
from pathlib import Path
import json
import sys

import numpy as np


def assess(root,reference):
    read=lambda file:json.loads(file.read_text(encoding='utf8'))
    st=read(root/'summary/status.json')
    assert st['complete'] and st['queries']==1728 and st['predictions']==5
    assert st['costs']['probability_order']==['correct_registered','wrong_registered','unregistered']
    q=read(root.parent/reference/'private/truth.json')['queries']
    index={v['id']:v['y'] for v in q}
    output=[]
    for n in (6,8,11,16,26):
        with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
            y=np.array([index[i] for i in f['ids']])
            prob=f['posterior']
            p=f['pred']
            chosen=f['scores'][:,0]>=0
            assert f['arms'][0]==st['primary']
        assert np.array_equal(np.bincount(y),np.full(36,48))
        assert prob.shape==(1728,3) and np.isfinite(prob).all() and np.min(prob)>=-1.e-7
        assert np.allclose(prob.sum(1),1.)
        known=y<n
        right=known&(p==y)
        wrong=known&~right
        actual=np.column_stack((right,wrong,~known)).astype(float)
        weights=np.where(known,.5/known.sum(),.5/(~known).sum())
        signed=prob[:,0]-prob[:,2]
        error=prob-actual
        row=dict(n=n,balanced_predicted=(weights@prob).tolist(),balanced_actual=(weights@actual).tolist(),
                 brier=float(weights@(error**2).sum(1)),log_score=float(-weights@(actual*np.log(prob.clip(1.e-12))).sum(1)))
        for k,mask in [('right',right),('wrong',wrong),('foreign',~known)]:
            row[k]=dict(count=int(mask.sum()),accepted=int(chosen[mask].sum()),
                        mean_probabilities=prob[mask].mean(0).tolist(),mean_advantage=float(signed[mask].mean()))
        output.append(row)
    return dict(name=root.name,primary=st['primary'],columns=st['costs']['probability_order'],
                weighting='known=unknown=0.5; all devices have 48 records',rows=output)


if __name__=='__main__':
    print(json.dumps([assess(Path('runs')/x,sys.argv[1]) for x in sys.argv[2:]],allow_nan=False))
