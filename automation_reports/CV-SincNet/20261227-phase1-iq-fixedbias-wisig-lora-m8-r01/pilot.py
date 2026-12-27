"""BTL1 local fixed-point bias on training IQ. No receiver labels passed to the fit."""
import sys,json,os
os.environ["CUDA_VISIBLE_DEVICES"]=""
import torch
import covariance_iq_run as c
from ramp_field import reference_rotation
from band_repair import align, rms
from odd_probe import tangent
torch.set_num_threads(2)
side=sys.argv[1]
if side=="wisig":
 import rx_run
 rx_run.bind()
ids,groups=c.bank.assignment(side)
m=c.dev.backbone(side,"BTL1").eval().requires_grad_(False)
out=[]
def train_reference(t,z):
 u,z=t/rms(t),z/rms(z)
 return align(u*reference_rotation(u,z),z)
def evaluate(z,x):
 second=torch.cat([m(a) for a in z.split(8)])
 u=z/rms(z)
 drift=tangent(u,second/rms(second)-u,True)
 err=tangent(u,train_reference(x,z)-u,True)
 d=drift/(1+(rms(drift)/.02).square()).sqrt()
 change=(drift*err.conj()).real.mean(1)
 return torch.stack((rms(drift).flatten(),rms(err).square().flatten(),change,rms(drift).square().flatten(),rms(err-d).square().flatten(),rms(err+d).square().flatten()),1)
with torch.no_grad():
 for j in (0,4,8,12):
  d,index,_=c.rows(side,j,ids,groups)
  index=index[::20]
  ix=torch.cat((3600+index,(index[:,None]*6+torch.arange(6)).T.flatten()))
  z=d['final'][ix]
  x=d['y'][3600+index].repeat(7,1)
  v=evaluate(z,x)
  assert v.isfinite().all() and len(v)==84
  for name,part in zip(c.b.VIEWS,v.chunk(7),strict=True):
   out.append([name,len(part),*part.mean(0).tolist()])
print(json.dumps(out))
