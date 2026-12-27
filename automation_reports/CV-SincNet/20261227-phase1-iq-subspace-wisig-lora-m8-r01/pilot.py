"""Cross-check cycle shrinkage on four source shards, not on targets."""
import sys,os,json
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['REC_FRAME_STUDY']='ZNT'
import torch
import frame_guard_run as bank
from frame_guard_run import channel_teacher as ref
from paired_curvature import noise_scale,rms
from cycle_field import PERIOD
torch.set_num_threads(2)
side=sys.argv[1]
if side=='wisig':
 import rx_run
 rx_run.bind()
ids,groups=bank.assignment(side)
records=[]
for j in (1,5,9,13,0,4,8,12):
 item=bank.bank.source(side,j,ids)
 train,_=bank.split(item,groups,bank.signature(side,"ZNT3")['held_rx'])
 ix=ref.indices(train).reshape(-1,6)[::10].flatten()
 s=ref.channel(side,j,ids,item,ix)
 y=item['data']['y'][ix]
 n=y.size(1)
 p=PERIOD[n]
 m=n//p
 beta=m/p
 def part(t):
  return t[:,:p*m].view(len(t),m,p)
 if j%4==1:
  t=part(s/rms(s)).reshape(-1,p)
  if j==1: R = t.mH@t
  else: R += t.mH@t
  if j==13:
   eig,U=torch.linalg.eigh(R/R.diagonal().real.mean())
   eig=eig.real.clamp_min(1.e-7)
  continue
 a=part(y)
 d,u=torch.linalg.eigh(a@a.mH/p)
 d=d.clamp_min(0)
 def estimate(noise):
  gate=d>noise*(1+beta**.5)**2
  rel=((d-(1+beta)*noise).square()-4*beta*noise.square()).clamp_min(0).sqrt()/d.clamp_min(1.e-10)
  return (u@((rel*gate)[:,:,None]*(u.mH@a))).flatten(1)
 raw=rms(y-s).square()
 floor=noise_scale(y).square()
 proxy=torch.minimum(floor,d.median(1,True).values/(1.-beta/3))
 def mse(t):return (t-s[:,:p*m]).abs().square().mean(1)/rms(s).square().flatten()
 z=part(estimate(raw))
 def wien(a0,noise):
  power=part(s).abs().square().mean((1,2))
  gain=eig[None]/(eig[None]+noise/power[:,None])
  return ((a0@U)*gain[:,None])@U.mH
 linear=wien(a,raw)
 combined=wien(z,raw/m)
 keep=eig.cumsum(0)/eig.sum()
 h=(z@U)*(keep>.001)
 rank99=(keep>.01).sum().item()
 rank999=(keep>.001).sum().item()
 values=torch.stack((mse(y[:,:p*m]),mse(z.flatten(1)),mse(linear.flatten(1)),mse(combined.flatten(1)),mse((h@U.mH).flatten(1)),raw[:,0]*0+rank99,raw[:,0]*0+rank999),1)
 assert values.isfinite().all()
 for pos,v in enumerate(bank.b.VIEWS[1:]):
  records.append([side,v,len(values[pos::6]),*values[pos::6].mean(0).tolist()])
print(json.dumps(records))
