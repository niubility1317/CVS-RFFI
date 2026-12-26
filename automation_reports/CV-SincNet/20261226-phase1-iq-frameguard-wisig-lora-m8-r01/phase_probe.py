"""Source only. Assess whether a single repetition slope predicts the relative carrier drift."""
import os,json,sys
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch
import frame_guard_run as r
from frame_guard_run import b,bank
from cycle_field import PERIOD
from ramp_field import reference_rotation
torch.set_num_threads(2)
s=sys.argv[1]
if s=='wisig':
 import rx_run
 rx_run.bind()
ids,groups=r.assignment(s)
N=b.N[s]
P=PERIOD[N]
def slope(z):
 # Adjacent and longer cyclic lags. Unwrap only relative to the in-packet lag-one estimate.
 a=torch.angle((z[:,P:]*z[:,:-P].conj()).mean(1))
 for t in (2,4):
  v=(z[:,t*P:]*z[:,:-t*P].conj()).mean(1)
  a=a+torch.angle(v*torch.exp(-1j*(t*a)))/t
 return a*(N/P)/(2*torch.pi)
def corr(z,x):
 return ((z*x.conj()).mean(1).abs()/(r.q.rms(x)*r.q.rms(z)).flatten()).clamp(0,1)
logs=[]
for j in (0,4,8,12):
 item=bank.source(s,j,ids)
 train,_=r.split(item,groups,r.signature(s,'SFQ3')['held_rx'])
 ix=train[::10]
 for l in ix.split(6):
  order=torch.cat((6*l[:,None]+torch.arange(6)[None],3600+l[:,None]),1).flatten()
  x=item['data']['y'][3600+l].repeat_interleave(7,0)
  z=item['data']['final'][order]
  freq=slope(z)
  c=slope(x)
  rot=reference_rotation(z,x)
  best=-torch.angle(rot[:,1])*N/(2*torch.pi)
  derot=z*torch.exp(-2j*torch.pi*freq[:,None]*torch.arange(N)/N)
  log=torch.stack([best.abs(),freq.abs(),c.abs(),(freq-best).abs(),(freq-c-best).abs(),
                   corr(z,x),corr(derot,x),corr(rot*z,x)],1)
  logs.append(log.reshape(-1,7,8))
v=torch.cat(logs)
assert v.shape==(96,7,8) and v.isfinite().all()
print(json.dumps(dict(zip((*b.VIEWS[1:],'clean'),v.mean(0).tolist()))))
