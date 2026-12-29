"""HoRFFI registration-size diagnostic, post-score source V features only."""
from itertools import combinations
from pathlib import Path
import csv,sys
import numpy as np


def topk(scores,labels,k):
    ix = np.argpartition(scores,k-1,axis=1)[:,:k]
    votes = np.eye(6,dtype=np.int16)[labels[ix]].sum(1)
    d = np.take_along_axis(scores,ix,1).mean(1)
    return votes.argmax(1),-d


def gallery(src):
    with np.load(src,allow_pickle=False) as f:
        assert f['z'].shape==(27000,512) and len(set(f['ids']))==27000
        z=f['z'].reshape(15,6,300,512)
    rows=[]
    labels=np.arange(6).repeat(48)
    for cell in range(15):
        # Every fixed probe has 4 other RX x 2 other days as eligible donor cells.
        donors=[i for i in range(15) if i//3!=cell//3 and i%3!=cell%3]
        assert len(donors)==8
        rng=np.random.default_rng(2026092701+cell)
        order=np.stack([rng.permutation(300) for _ in donors])
        q=z[cell,:,:48].reshape(-1,512)
        # Round-robin across donors, prefix nested for every enrollment budget.
        pool=np.stack([z[d][:,ix] for d,ix in zip(donors,order)],axis=2).reshape(6,-1,512)
        bank=pool[:,:500].reshape(-1,512)
        d=np.sqrt(np.maximum((q*q).sum(1)[:,None]+(bank*bank).sum(1)[None]-2*(q@bank.T),0.))
        d=d.reshape(len(q),6,500)
        for shots in (5,100,500):
            labels_db=np.arange(6).repeat(shots)
            dist=d[:,:,:shots].reshape(len(q),-1)
            for k in (5,15):
                p,_=topk(dist,labels_db,k)
                auc=[]
                for pair in combinations(range(6),2):
                    valid=~np.isin(labels_db,pair)
                    hit=~np.isin(labels,pair)
                    _,s=topk(dist[:,valid],labels_db[valid],k)
                    unk=np.sort(s[~hit])
                    auc.append(((np.searchsorted(unk,s[hit],side='left')+
                                 np.searchsorted(unk,s[hit],side='right'))/(2*len(unk))).mean())
                rows.append(dict(probe_cell=cell,shots=shots,k=k,closed=float(np.mean(p==labels)),
                                 proxy_auc=float(np.mean(auc)),probe_count=len(q)))
    return rows


if __name__=='__main__':
    rows=gallery(Path(sys.argv[1]))
    assert len(rows)==90
    with Path(sys.argv[2]).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for k in (15,5):
        for shots in (5,100,500):
            group=[r for r in rows if r['k']==k and r['shots']==shots]
            print(k,shots,len(group),*[round(100*np.mean([r[key] for r in group]),3)
                                      for key in ['closed','proxy_auc']])
