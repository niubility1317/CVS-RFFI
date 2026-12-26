"""Read only R148 source U calibration waves from the matched BTL1 bank."""
import os,sys,json
os.environ["CUDA_VISIBLE_DEVICES"]=""
import numpy as np
import torch
import frame_guard_run as r
from frame_guard_run import b,bank,direct
side=sys.argv[1]
if side=="wisig":
 import rx_run
 rx_run.bind()
ids,groups=r.assignment(side)
results=[]
torch.set_num_threads(2)
for j in (0,4,8,12):
 item=bank.source(side,j,ids)
 train,_=r.split(item,groups,r.signature(side,"SFQ3")['held_rx'])
 ids0=train[::10]
 index=torch.cat((6*ids0[:,None]+torch.arange(6)[None],3600+ids0[:,None]),1).flatten()
 data=item['data']
 def norm(t):
  return t/t.abs().square().mean(1,True).sqrt().clamp_min(1.e-8)
 x=norm(data['y'][3600+ids0].repeat_interleave(7,0))
 for key in ("y","final"):
  z=norm(data[key][index])
  corr=x.conj()*z
  n=x.shape[1]
  base=corr.mean(1).abs()
  ramp=torch.fft.fft(corr,n=n*4,dim=1).abs()/n
  peak,where=ramp.max(1)
  offset=torch.minimum(where,n*4-where)/4
  lag=torch.fft.ifft(torch.fft.fft(x).conj()*torch.fft.fft(z),dim=1).abs()/n
  local=corr.view(len(x),16,-1).mean(2).abs().mean(1)
  for v,name in enumerate((*b.VIEWS[1:],"clean")):
   rows=torch.stack((base,peak,offset,lag.amax(1),local),1)[v::7]
   assert rows.isfinite().all()
   results.append([key,name,len(rows),*rows.mean(0).tolist()])
print(json.dumps(results))
