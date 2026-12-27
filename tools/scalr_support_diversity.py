"""P01 support-only diversity analysis under fixed extra phase-estimation budget."""
import argparse
import csv
from pathlib import Path

import numpy as np

from experiments.pamf_phase2_practical.milkr import scalr_neighbor as near
from tools.scalr_rotate_support import band, core, folds, load_support


def balanced(y,first,rng):
    """Each of four disjoint blocks uses 20 rows. All schemes exhaust the same 80."""
    arrival=np.flatnonzero(y>=first)
    groups=np.unique(y[arrival])
    assert len(groups)==20 and np.all(np.bincount(y[arrival])[first:]==4)
    slots=np.stack([rng.permutation(np.flatnonzero(y==c)) for c in rng.permutation(groups)])
    yield 'none',[np.array([],int)]
    for count in (5,10,20):
        take=20//count
        blocks=[block[:,j:j+take].ravel() for block in np.split(slots,20//count)
                for j in range(0,4,take)]
        assert len(blocks)==4 and np.array_equal(np.sort(np.concatenate(blocks)),arrival)
        assert all(len(rows)==20 and len(np.unique(y[rows]))==count for rows in blocks)
        yield f'{count}x{take}',blocks
    yield 'all',[arrival]


def estimate(u,v,select):
    """Estimate a phase map without the tested identities."""
    profile=core.parent.Profile.fit(u[select])
    lags,template=core.correlations(u[select],profile)
    t,_=core.transform(u,profile,lags,template)
    x,_=core.transform(v,profile,lags,template)
    return abs(x[:,None]-t[None,:]),t


def scale_from(t,y,scale_mask):
    i,j=np.triu_indices(len(y),1)
    keep=(y[i]==y[j])&scale_mask[i]&scale_mask[j]
    width=max(float(np.median(abs(t[i[keep]]-t[j[keep]]))),1e-5)
    return width,int(keep.sum())


def experiment(root,rx,factorial=False):
    features,ids,_=load_support(root,rx)
    iq=features.pop('observed_iq')
    y=np.arange(len(ids))//5
    first=features['teacher_probs'].shape[1]
    assert first==6 and len(ids)==130
    x=band.wave.project(iq)
    pamf=near.prism.pamf(features)
    for seed in range(37,43):
        rng=np.random.default_rng(88000+seed)
        for j,(tr,te) in enumerate(folds(y,ids,seed,shots=4)):
            assert not set(ids[tr])&set(ids[te])
            labels=y[tr]
            splits=list(balanced(labels,first,rng))
            for fold in (0,1):
                tested=np.arange(fold,first,2)
                sample=te[np.isin(y[te],tested)]
                assert len(sample)==len(tested)
                similarity=near.loc.affinity(pamf[sample],pamf[tr]).mean(0)
                for key,blocks in splits:
                    if factorial and key not in ('none','all'):
                        continue
                    for block,rows in enumerate(blocks):
                        select=(labels<first)&~np.isin(labels,tested)
                        select[rows]=True
                        assert not np.isin(labels[select],tested).any()
                        assert select.sum()==12+len(rows)
                        eligible=~np.isin(labels,tested)
                        d,t=estimate(x[tr],x[sample],select)
                        w,pairs=scale_from(t,labels,select)
                        if key=='none':
                            base_width,base_pairs=w,pairs
                        scales=[('fixed',base_width,base_pairs),('estimated',w,pairs)]
                        if factorial:
                            scales=[]
                            for side,mask in [('old',eligible&(labels<first)),('pooled',eligible)]:
                                width,count=scale_from(t,labels,mask)
                                scales.append((side,width,count))
                        for scale,width,pairs in scales:
                            scores=near.peak(similarity/(1+(d/width)**2),labels)
                            win=scores.argmax(1)
                            correct=win==y[sample]
                            if key=='none' and scale in ('old','fixed'):
                                baseline=correct
                            yield dict(rx=rx,seed=seed,holdout=j,fold=fold,design=key,block=block,
                                       extra=len(rows),scale=scale,width=width,pairs=pairs,
                                       count=len(sample),hits=int(correct.sum()),
                                       repaired=int((correct&~baseline).sum()),broken=int((~correct&baseline).sum()))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--factorial',action='store_true',help='Vary permissions for the map and for within-class pairs separately')
    args=ap.parse_args()
    records=[r for rx in ('1-1','14-7') for r in experiment(args.root,rx,args.factorial)]
    with args.output.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(records[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(records)
