"""P01 support-only factorial replay of the R88 scoring path, including all prefixes."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from tools.scalr_rotate_support import (
    band, cc, core, decisions, ex, folds, held, load_support, mix, native_grams, reliability, renew,
)
from tools.scalr_support_diversity import scale_from


def refit(op,width,y,raw):
    """Keep the full classification and whitening budget across map/width choices."""
    g=core.kernels(op.phase,op.phase,raw,band.gram(op.aligned,op.aligned)[0],width)
    coef,bias=core.wave.fit_operators(g,y,('joint',))
    return replace(op,width=width,coef=coef,bias=bias)


def combinations(old,full,y,raw):
    yield 'joint',full
    for key,op,mask in [('old',old,y<6),('width',old,y>=0),('template',full,y<6)]:
        width,_=scale_from(op.phase,y,mask)
        yield key,refit(op,width,y,raw)
    yield 'transport',refit(full,old.width,y,raw)


def replay(root,folder,rx,shots,seed):
    features,ids,_=load_support(root,rx)
    iq=features.pop('observed_iq')
    path=folder/(('k3_' if shots==3 else '')+f'{rx}_{seed:03d}.npz')
    with np.load(path,allow_pickle=False) as z:
        data=dict(z)
    order=(5*data['classes'][:,None]+np.arange(5)).ravel()
    y=data['y']
    assert np.array_equal(data['teacher'],features['teacher_probs'][order])
    replacements={}
    for n in (11,16,26):
        for train,test in folds(y,ids[order],seed,shots=shots):
            tr=train[y[train]<n]
            assert not set(ids[order[tr]])&set(ids[order[test]])
            X,V=held.subset(features,order[tr]),held.subset(features,order[test])
            u,v=band.wave.project(iq[order[tr]]),band.wave.project(iq[order[test]])
            g,b=band.gram(u,u),band.gram(v,u)
            k=cc.context_kernel(X,X,u,u,g)
            q=cc.context_kernel(V,X,v,u,b)
            pa,pb=native_grams(X,V)
            _,weights=reliability(pa,y[tr])
            _,latent=mix(pa,pb,weights)
            physical,matched=renew.near.match(b[0],latent,y[tr])
            old=core.Adaptation.fit(u,y[tr],g[0],y[tr]<6,'old')
            full=core.Adaptation.fit(u,y[tr],g[0],y[tr]<n,'joint')
            left=ex.auxiliary(old,u,g[0],training=True)
            right=ex.auxiliary(old,v,b[0])[0]
            for mode,op in combinations(old,full,y[tr],g[0]):
                a=ex.auxiliary(op,u,g[0],training=True)
                c,_,score=ex.auxiliary(op,v,b[0])
                gram=(k+.5*(a+left))*.25
                cross=(q+.5*(c+right))*.25
                space=ex.Geometry.fit(gram,y[tr],embedding_weight=2.)
                dist=space.distances(cross)
                z=cross@space.projection@space.ridge
                rows=dict(physical=physical,matched=matched,conditional_joint=renew.near.conditioned(op,v,latent,y[tr]),
                          emb=z,simplex=renew.simplex(space,cross,dist[1]),white=dist[1],four=dist[-1],joint=score)
                for key,value in rows.items():
                    target=key+str(n)
                    if mode=='joint' and target in data:
                        np.testing.assert_allclose(value,data[target][test],atol=1e-7)
                    replacements.setdefault(mode,{}).setdefault(target,np.full((len(y),n),np.nan))[test]=value
    reference=None
    for mode,changed in replacements.items():
        assert all(np.isfinite(x).all() for x in changed.values())
        stages=list(decisions({**data,**changed},'neighbor'))
        if mode=='joint':
            reference=stages
        for k,n,score,ref in zip((6,11,16),(11,16,26),stages[1:],reference[1:],strict=True):
            hit=score.argmax(1)==y
            base=ref.argmax(1)==y
            row=dict(rx=rx,shots=shots,seed=seed,n=n,mode=mode)
            for group,active in [('old',y<6),('new',(y>=6)&(y<n)),('arriving',(y>=k)&(y<n))]:
                row[group+'_fixed']=int((hit&~base&active).sum())
                row[group+'_broken']=int((~hit&base&active).sum())
                row[group+'_correct']=int((hit&active).sum())
                row[group+'_total']=int(active.sum())
            yield row


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('folder',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--rx',choices=['1-1','14-7'],required=True)
    parser.add_argument('--shots',type=int,choices=[3,4],required=True)
    args=parser.parse_args()
    with args.output.open('x',encoding='utf8',newline='') as f:
        for seed in range(1,43):
            rows=list(replay(args.root,args.folder,args.rx,args.shots,seed))
            if seed==1:
                writer=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            print(seed,flush=True)
