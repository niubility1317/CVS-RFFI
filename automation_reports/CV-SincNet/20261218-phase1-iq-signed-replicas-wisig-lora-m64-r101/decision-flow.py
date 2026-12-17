"""Paired changes of decisions across existing frozen rows. No truth or IQ input."""
import sys,json
import numpy as np
from pathlib import Path
r98,r99,r100,r101=map(Path,sys.argv[1:5])
rows=[]
for side,k,count in (("wisig",6,33600),("lora",10,6000)):
    for suffix in ("","B","C"):
        prior=(r99 if suffix else r98)/side/("AVP14"+suffix)/"predictions.npz"
        current=(r101 if suffix else r100)/side/("SRK1"+suffix)/"predictions.npz"
        hist={}
        with np.load(prior,allow_pickle=False) as p,np.load(current,allow_pickle=False) as q:
            assert set(p.files)==set(q.files)
            for key in p.files:
                a,b=p[key],q[key]
                view=key.split("__")[-1]
                if view=="ids":
                    assert np.array_equal(a,b)
                    continue
                assert np.array_equal(a[:,0],b[:,0])
                pair=(k*a[:,1]+b[:,1]).astype(int)
                hist[view]=hist.get(view,0)+np.bincount(pair,minlength=k*k).reshape(k,k)
        assert len(hist)==7 and all(m.sum()==count for m in hist.values())
        hist["six"]=sum(m for v,m in hist.items() if v!="clean")
        for v,m in hist.items():
            for i,j in np.ndindex(m.shape):
                rows.append(dict(side=side,seed=suffix or "A",scene=v,old=i,new=j,n=int(m[i,j])))
print(json.dumps(rows))
