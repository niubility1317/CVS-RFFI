"""K3/K4 stress test for the R86 four-view embedding. Physical P01 supports only."""
import argparse
import csv
from pathlib import Path

import numpy as np
from tools.scalr_rotate_support import band, cc, core, decisions, ex, folds, held, load_support, renew

def episodes(root,folder,rx,shots,first,last,*,neighbors=False):
    features,ids,_=load_support(root,rx)
    iq=features.pop('observed_iq')
    for seed in range(first,last):
        name=('k3_' if shots==3 else '')+rx+'_%03d.npz'%seed
        with np.load(folder/name,allow_pickle=False) as z:
            data=dict(z)
        order=(5*data['classes'][:,None]+np.arange(5)).ravel()
        y=data['y']
        assert np.array_equal(data['teacher'],features['teacher_probs'][order])
        for n in (11,16,26):
            for train,test in folds(y,ids[order],seed,shots=shots):
                tr=train[y[train]<n]
                assert set(ids[order[tr]]).isdisjoint(ids[order[test]])
                X=held.subset(features,order[tr])
                V=held.subset(features,order[test])
                u=band.wave.project(iq[order[tr]])
                v=band.wave.project(iq[order[test]])
                g=band.gram(u,u);b=band.gram(v,u)
                k=cc.context_kernel(X,X,u,u,g);q=cc.context_kernel(V,X,v,u,b)
                def cal(G,Q):
                    op=ex.Geometry.fit(G,y[tr],embedding_weight=2.)
                    d=op.distances(Q)
                    fixed=renew.simplex(op,Q,d[1])
                    z=Q@op.projection@op.ridge
                    return d[-1],fixed,z
                rows=[]
                extra={}
                if neighbors:
                    from tools.scalr_rotate_support import native_grams, reliability, mix
                    pa,pb=native_grams(X,V)
                    _,weights=reliability(pa,y[tr])
                    _,latent=mix(pa,pb,weights)
                    extra['physical'],extra['matched']=renew.near.match(b[0],latent,y[tr])
                for mask,mode in ((y[tr]<n,'joint'),(y[tr]<6,'old')):
                    op=core.Adaptation.fit(u,y[tr],g[0],mask,mode)
                    a=ex.auxiliary(op,u,g[0],training=True)
                    c=ex.auxiliary(op,v,b[0])[0]
                    if neighbors:
                        extra['conditional_'+mode]=renew.near.conditioned(op,v,latent,y[tr])
                    rows.append((a,c))
                left,right=rows
                a,c=(left[0]+right[0])/2,(left[1]+right[1])/2
                main,s,z=cal((k+a)/4,(q+c)/4)
                assert np.allclose(main,data['four'+str(n)][test],atol=1e-7)
                for key,arr in [('simplex',s),('emb',z),*extra.items()]:
                    data.setdefault(key+str(n),np.full((len(y),n),np.nan))[test]=arr
            for key in ('simplex','emb',*extra):
                assert np.isfinite(data[key+str(n)]).all()
        yield seed,data


def compare(root,folder,*,neighbors=False):
    arms=('reconcile','align_rank','align_gate','align_guard','align')
    last,study=37,24
    if neighbors:
        arms=('align','neighbor_rank','neighbor_gate','neighbor_free','neighbor_static','neighbor')
        last,study=43,30
    for rx in ('1-1','14-7'):
        for shots in (3,4):
            for seed,d in episodes(root,folder,rx,shots,1,last,neighbors=neighbors):
                y=d['y']
                cohort=d['classes'][y]
                ref=list(decisions(d,arms[0]))
                for key in arms:
                    series=list(decisions(d,key))
                    for prev,out,baseline in zip(series[:-1],series[1:],ref[1:],strict=True):
                        k,n=prev.shape[1],out.shape[1]
                        row=dict(rx=rx,order=seed,split='study' if seed<=study else 'previous' if seed<=study+6 else 'reserved',
                                 shots=shots,n=n-6,arm=key)
                        hit=out.argmax(1)==y
                        prior=prev.argmax(1)==y
                        previous=baseline.argmax(1)==y
                        for tag,active in [('old',y<6),('new',(y>=6)&(y<n)),('current',(y>=k)&(y<n))]:
                            row[tag+'_n']=int(active.sum())
                            row[tag+'_correct']=int((active&hit).sum())
                            row[tag+'_fixed']=int((active&hit&~previous).sum())
                            row[tag+'_broken']=int((active&~hit&previous).sum())
                        row['old_lost']=int(((y<6)&prior&~hit).sum())
                        delta=(hit.astype(int)-previous.astype(int))*(y<n)
                        diffs=np.bincount(cohort,weights=delta,minlength=len(d['classes'])).astype(int)
                        row.update({'delta_'+str(i):int(v) for i,v in enumerate(diffs)})
                        yield row


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('cache',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--neighbors',action='store_true')
    args=parser.parse_args()
    rows=list(compare(args.root,args.cache,neighbors=args.neighbors))
    with args.output.open('x',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
