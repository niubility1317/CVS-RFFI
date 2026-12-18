"""Post-score attribution using frozen predicted classes only, without any truth or raw samples."""
import sys,json
from pathlib import Path
import numpy as np
r98,r100,r111=map(Path,sys.argv[1:4])
rows=[]
for side,n in [('wisig',33600),('lora',6000)]:
    def load(root,key):
        with np.load(root/side/key/'predictions.npz',allow_pickle=False) as file:
            return {k:file[k] for k in file.files}
    anchors=[load(r98,'AVP14'),load(r100,'SRK1')]
    for j in range(48):
        k='RBG'+str(j)
        ref=anchors[(j//6)%2]
        d=load(r111,k)
        assert set(d)==set(ref)
        counts={}
        for name,x in d.items():
            group,v=name.split('__')
            if v=='ids':
                assert np.array_equal(x,ref[name])
                continue
            assert np.array_equal(x[:,0],ref[name][:,0])
            if v=='clean':
                continue
            label=ref[group+'__clean'][:,0]
            before=ref[name][:,1]==label
            after=x[:,1]==label
            count=np.array([len(x),before.sum(),after.sum(),(~before&after).sum(),(before&~after).sum()])
            counts[v]=counts.get(v,0)+count
        assert len(counts)==6 and all(row[0]==n for row in counts.values())
        counts['six']=sum(counts.values())
        for scene,v in counts.items():
            rows.append(dict(side=side,arm=k,scene=scene,**dict(zip(['n','before','after','fixed','damaged'],v.tolist()))))
print(json.dumps(rows))