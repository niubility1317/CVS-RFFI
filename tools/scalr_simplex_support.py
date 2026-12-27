"""WiSig P01 supports, 8 physical fold schedules. No query or true query labels."""
import argparse
import csv
from pathlib import Path

import numpy as np
from tools.scalr_rotate_support import band, cc, core, ex, folds, held, load_support
from scipy.linalg import solve

def cal(g,q,y):
    geo=ex.Geometry.fit(g,y,embedding_weight=2.)
    old=geo.distances(q)
    K=g@geo.projection
    K=(K+K.T)/2
    Y=np.eye(y.max()+1)[y]
    M=Y/Y.sum(0)
    w=q@geo.projection
    D=old[1]**2
    # Second component norm in label embedding.
    yield 'combined',old[-1]
    for a in (.1,1.):
        inv=solve(K+a*np.eye(len(g)),np.eye(len(g)),assume_a='pos')
        L=inv@Y
        z=w@L
        cen=M.T@K@L
        loo=M.T@(Y-L/np.diag(inv)[:,None])
        for key,centers in [('fit',cen),('loo',loo),('half',(cen+loo)/2),('self',np.eye(Y.shape[1]))]:
            embed=((z[:,None]-centers[None])**2).sum(2)
            yield str(a)+key,np.sqrt(D+2*embed)
        hz=z/(np.linalg.norm(z,axis=1,keepdims=True)+1e-8)
        for key,centers in [('sphere',cen),('loo_sphere',loo)]:
            centers=centers/np.linalg.norm(centers,axis=1,keepdims=True)
            yield str(a)+key,np.sqrt(D+2*((hz[:,None]-centers[None])**2).sum(2))

def run(root,rx,shots):
    features,ids,_=load_support(Path(root),rx)
    iq=features.pop('observed_iq')
    y=np.arange(130)//5
    groups={}
    for j in range(1,9):
        for tr,te in folds(y,ids,j,shots=shots):
            X=held.subset(features,tr)
            V=held.subset(features,te)
            train=band.wave.project(iq[tr]);test=band.wave.project(iq[te])
            g=band.gram(train,train);b=band.gram(test,train)
            k=cc.context_kernel(X,X,train,train,g);q=cc.context_kernel(V,X,test,train,b)
            for mask,mode in ((y[tr]<26,'joint'),(y[tr]<6,'old')):
                op=core.Adaptation.fit(train,y[tr],g[0],mask,mode)
                k+=.5*ex.auxiliary(op,train,g[0],training=True)
                q+=.5*ex.auxiliary(op,test,b[0])[0]
            assert np.array_equal(y[te],np.arange(26))
            for name,d in cal(k/4,q/4,y[tr]):
                right=np.diag(d)
                gap=np.where(np.eye(26),np.inf,d).min(1)
                groups.setdefault(name,[]).append((gap-right)/(gap+right))
    for name,items in groups.items():
        x=np.asarray(items)
        yield dict(rx=rx,shots=shots,geometry=name,old=100*np.mean(x[:,:6]>0),
                   new=100*np.mean(x[:,6:]>0),mean_gap=x.mean(),p10=np.quantile(x,.1))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    rows=[row for rx in ('1-1','14-7') for shots in (3,4) for row in run(args.root,rx,shots)]
    with args.output.open('x',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
