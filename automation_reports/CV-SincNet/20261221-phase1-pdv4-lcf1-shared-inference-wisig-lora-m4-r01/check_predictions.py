import numpy as np
import json
from pathlib import Path
base=Path('/home/szu2070436088/2510044040/CV-SincNet/runs/20261221-phase1-pdv4-lcf1-decision-distill-wisig-lora-m26-r01')
fast=Path('/home/szu2070436088/2510044040/CV-SincNet/runs/20261221-phase1-pdv4-lcf1-shared-inference-wisig-lora-m4-r01')
def load(p,s,k):
 q=p/s/k
 meta=json.loads((q/'complete.json').read_text())
 assert meta['side']==s and meta['arm']==k and meta['truth_read'] is False
 with np.load(q/'predictions.npz',allow_pickle=False) as a:
  return {n:a[n] for n in a.files}
stats={}
for s in ('wisig','lora'):
 stats[s]={}
 for key,parent in (('PDS3','PDP3'),('LCS3','LCD3')):
  point=stats[s][key]={}
  a,b=load(fast,s,key),load(base,s,parent)
  assert a.keys()==b.keys()
  for name,x in a.items():
   view=name.split('__')[-1]
   y=b[name]
   if view=='ids':
    assert np.array_equal(x,y)
    continue
   assert x.shape==y.shape and np.array_equal(x[:,0],y[:,0])
   v=point.setdefault(view,dict(n=0,changed=0,max_rms_stat_delta=0.))
   v['n']+=len(x)
   v['changed']+=int(np.sum(x[:,1]!=y[:,1]))
   v['max_rms_stat_delta']=max(v['max_rms_stat_delta'],float(np.max(np.abs(x[:,2]-y[:,2]))))
  assert len(point)==7 and all(q['n']==(33600 if s=='wisig' else 6000) for q in point.values())
print(json.dumps(stats))
