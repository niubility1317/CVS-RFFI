"""Support-only sensitivity to estimating class centers and within-class scatter.

No query inputs. All transforms are computed from the training part of each
physical fold, independently for each receiver and registration prefix.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from tools.scalr_pamf_branches import candidates
from tools.scalr_rotate_support import ex, folds, load_support, decisions


def metrics(g,q,y):
    geometry=ex.Geometry.fit(g,y,embedding_weight=2.)
    base=geometry.distances(q)[-1]
    m=geometry.weights
    train=g@geometry.projection
    test=q@geometry.projection
    z=train@geometry.ridge
    v=test@geometry.ridge
    # Joint RKHS plus ridge embedding. Each raw input kernel has unit diagonal.
    K=train+z@z.T
    L=test+v@z.T
    own=1-((q@geometry.remove)*q).sum(1)+(v*v).sum(1)
    C=m.T@K@m
    u=np.diag(C)
    dist=own[:,None]+u-2*L@m
    np.testing.assert_allclose(base**2,dist,atol=2e-8)
    k=np.bincount(y)
    scatter=(np.diag(K)@m-u)*k/(k-1)
    yield 'r74',base
    yield 'variance_adjusted',np.sqrt((dist-scatter/k).clip(min=0))
    yield 'predictive',np.sqrt((dist+scatter/k).clip(min=0))
    # Angular class means, before and after removing the support mean.
    for shift in (False,True):
        if shift:
            a=K.mean(1)
            b=L.mean(1)
            mu=a.mean()
            l=L-b[:,None]-a+mu
            w=K-a[:,None]-a+mu
            e=own-2*b+mu
        else:
            l,w,e=L,K,own
        cnorm=np.sqrt(np.diag(m.T@w@m).clip(min=1e-12))
        angle=(l@m)/cnorm/np.sqrt(e[:,None].clip(min=1e-12))
        yield 'center_cos' if shift else 'cos',np.sqrt((2-2*angle).clip(min=0))
        if shift:
            # Normalize each observation before averaging the support class.
            norm=np.sqrt(np.diag(w).clip(min=1e-12))
            mass=m/norm[:,None]
            cross=l@mass/np.sqrt(e[:,None].clip(min=1e-12))
            yield 'center_unit',np.sqrt((1+np.diag(mass.T@w@mass)-2*cross).clip(min=0))
    # Isotropic shrinkage plus class-specific centered scatter in joint space.
    # Woodbury yields ||z||^2 - h (C+lambda I)^(-1) h^T >= 0 on each class.
    local=dist.copy()
    scale=scatter.mean()
    for j,count in enumerate(k):
        select=np.flatnonzero(y==j)
        H=np.eye(count)-np.ones((count,count))/count
        block=K[np.ix_(select,select)]
        h=(L[:,select]-block.mean(0))@H
        Cj=H@block@H+scale*(count-1)*np.eye(count)
        local[:,j]-=(np.linalg.solve(Cj,h.T).T*h).sum(1)
    yield 'class_cov',np.sqrt(local.clip(min=0))


def episode(root,cache,rx,seed,shots):
    prefix='k3_' if shots==3 else ''
    with np.load(cache/f'{prefix}{rx}_{seed:03d}.npz',allow_pickle=False) as file:
        d=dict(file)
    f,ids,_=load_support(root,rx)
    iq=f.pop('observed_iq')
    x=iq[:,0]+1j*iq[:,1]
    order=d['classes']
    ix=(order[:,None]*5+np.arange(5)).ravel()
    y=d['y']
    results={}
    for tr,te in folds(y,ids[ix],seed,shots=shots):
        a,b=ix[tr],ix[te]
        def subset(rows):
            return {key:value[rows] for key,value in f.items()}
        key,g,q,_=next(candidates(x[a],x[b],subset(a),subset(b),y[tr]))
        assert key=='r74'
        for mode,value in metrics(g,q,y[tr]):
            result=results.setdefault(mode,np.full(d['four26'].shape,np.nan))
            assert np.isnan(result[te]).all()
            result[te]=value
    np.testing.assert_allclose(results['r74'],d['four26'],atol=2e-7)
    winner=list(decisions(d,'reconcile'))[-1].argmax(1)
    for mode,value in results.items():
        assert np.isfinite(value).all()
        pred=value.argmin(1)
        row=np.arange(len(y))
        truth=value[row,y]
        rival=np.where(np.arange(len(order))==y[:,None],np.inf,value).min(1)
        gap=(rival-truth)/(rival+truth).clip(min=1e-12)
        for group,mask in [('all',y>=0),('old',y<6),('new',y>=6)]:
            agree=mask&(winner==pred)
            yield dict(receiver=rx,order=seed,split='development' if seed<=18 else 'previously_held',
                       fit_count=shots,group=group,method=mode,count=int(mask.sum()),
                       correct=int((pred[mask]==y[mask]).sum()),mean_gap=float(gap[mask].mean()),
                       p10=float(np.quantile(gap[mask],.1)),agree=int(agree.sum()),
                       agree_correct=int((agree&(pred==y)).sum()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('cache',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    rows=[r for rx in ('1-1','14-7') for seed in range(1,25) for shots in (3,4)
          for r in episode(args.root,args.cache,rx,seed,shots)]
    with args.output.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
