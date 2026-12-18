"""Check the same-proposal veto against frozen outputs. No truth or raw signal."""
import sys,json
from pathlib import Path
import numpy as np
r98,r100,r110=map(Path,sys.argv[1:4])
out=[]
for side,n in [('wisig',33600),('lora',6000)]:
    def read(folder,k):
        with np.load(folder/side/k/'predictions.npz',allow_pickle=False) as z:
            return {t:z[t] for t in z.files}
    left,right=read(r98,'AVP14'),read(r100,'SRK1')
    for j in range(0,48,6):
        before=left if j%12==0 else right
        g,h,s=[read(r110,'DHP'+str(j+i)) for i in [0,1,5]]
        assert set(g)==set(h)==set(s)==set(left)==set(right)
        counts={}
        for key,x in before.items():
            v=key.split('__')[-1]
            cols=[a[key] for a in (left,right,g,h,s)]
            if v=='ids':
                assert all(np.array_equal(t,x) for t in cols)
                continue
            assert all(np.array_equal(t[:,0],x[:,0]) for t in cols)
            a,b,p,q,m=[t[:,1] for t in cols]
            z=x[:,1]
            nonref=p!=z
            values=np.array([len(p),nonref.sum(),(q!=z).sum(),(nonref&(q==z)).sum(),
                             ((q!=z)&(q!=p)).sum(),((m!=a)&(m!=b)).sum(),(m!=z).sum()],dtype=int)
            counts[v]=counts.get(v,0)+values
        assert len(counts)==7 and all(row[0]==n for row in counts.values())
        counts['six']=sum(row for v,row in counts.items() if v!='clean')
        for view,row in counts.items():
            out.append(dict(side=side,base='DHP'+str(j),veto='DHP'+str(j+1),other='DHP'+str(j+5),scene=view,
                       **dict(zip(['n','change_proposal','change_veto','reverted','outside_veto','outside_other','change_other'],row.tolist()))))
print(json.dumps(out))