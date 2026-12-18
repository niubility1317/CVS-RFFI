"""Verify the two-restorer policies against already fixed readouts. No truth or raw input."""
import sys,json
from pathlib import Path
import numpy as np
r98,r100,r107=map(Path,sys.argv[1:4])
out=[]
for s,n in [('wisig',33600),('lora',6000)]:
    def load(folder,k):
        with np.load(folder/s/k/'predictions.npz',allow_pickle=False) as data:
            return {a:data[a] for a in data.files}
    left=load(r98,'AVP14')
    right=load(r100,'SRK1')
    for j in range(2,32,4):
        k='RAC'+str(j)
        player=load(r107,k)
        assert set(player)==set(left)==set(right)
        totals={}
        for name,a in left.items():
            b,z=right[name],player[name]
            view=name.split('__')[-1]
            if view=='ids':
                assert np.array_equal(a,b) and np.array_equal(a,z)
                continue
            assert np.array_equal(a[:,0],b[:,0]) and np.array_equal(b[:,0],z[:,0])
            l,r,y=a[:,1],b[:,1],z[:,1]
            changes=(l!=r)
            v=np.array([len(y),changes.sum(),(changes&(l==y)).sum(),(changes&(r==y)).sum(),
                        ((l!=y)&(r!=y)).sum(),(l!=y).sum(),(r!=y).sum()],dtype=int)
            totals[view]=totals.get(view,0)+v
        assert len(totals)==7 and all(v[0]==n for v in totals.values())
        totals['six']=sum(v for name,v in totals.items() if name!='clean')
        for view,v in totals.items():
            out.append(dict(side=s,arm=k,scene=view,**dict(zip(
                ['n','disagree','to_AVP','to_SRK','outside','different_AVP','different_SRK'],v.tolist()))))
print(json.dumps(out))