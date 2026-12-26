"""No query access. Analyze packet-local singular values on the source IQ bank."""
import os,sys,json
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch
import frame_guard_run as r
from frame_guard_run import b,bank
from cycle_field import PERIOD
side=sys.argv[1]
if side=="wisig":
 import rx_run
 rx_run.bind()
ids,groups=r.assignment(side)
torch.set_num_threads(1)
results=[]
for j in (0,4,8,12):
 item=bank.source(side,j,ids)
 train,_=r.split(item,groups,8 if side=="wisig" else 4)
 ix=train[::10]
 index=torch.cat((6*ix[:,None]+torch.arange(6)[None],3600+ix[:,None]),1).flatten()
 data=item['data']
 for key,t in (("raw",data["y"][index]),("restored",data["final"][index]),("reference",data["y"][3600+ix].repeat_interleave(7,0))):
  p=PERIOD[t.size(1)]
  z=t[:,:t.size(1)//p*p].reshape(len(t),-1,p)
  value=torch.linalg.eigvalsh(z@z.mH).clamp_min(0.)
  frac=value/value.sum(1,True)
  for i,v in enumerate((*b.VIEWS[1:],"clean")):
   rows=frac[i::7]
   features=torch.stack((rows[:,-1],rows[:,-2],rows[:,-3],rows[:,:-3].sum(1),rows.median(1).values),1)
   assert features.isfinite().all()
   results.append([key,v,len(rows),*features.sum(0).tolist()])
print(json.dumps(results))
