"""Source ablation: variable projection on the recovered packet using received vs pre-noise signals."""
import sys,json,os
os.environ["CUDA_VISIBLE_DEVICES"]=""
import torch
os.environ['REC_NOISE_STUDY']='PWB'
import noise_extrapolation_run as r
import covariance_iq_run as c
import channel_teacher as ref
from iq_inverse import delay, LAGS
from ramp_field import reference_rotation
from band_repair import align,rms
from odd_probe import tangent
torch.set_num_threads(2)
side=sys.argv[1]
if side=="wisig":
 import rx_run
 rx_run.bind()
ids,groups=c.bank.assignment(side)
prior = r.restore(side,"PWB1").calibrator
out=[]

def update(u,v,timevary):
 n=u.size(1)
 a=torch.stack([delay(u,k) for k in LAGS],1)
 a=torch.cat((a,a.conj()),1)
 t=torch.linspace(-1.,1.,n)
 if timevary:a=torch.cat((a,a*t),1)
 h=torch.linalg.solve(a.conj()@a.transpose(1,2)/n+.002*torch.eye(a.size(1)),(a.conj()*v[:,None]).mean(2))
 h=h[:,:,None]
 r=v-(a*h).sum(1)
 if timevary:h=h[:,:12]+t*h[:,12:]
 f,g=h.chunk(2,1)
 d=sum(delay(b,-k) for k,b in zip(LAGS,(f.conj()*r[:,None]+g*r[:,None].conj()).unbind(1),strict=True))
 den=h.abs().square().sum(1).mean(1,True)
 return tangent(u,d/(den+.05),True),rms(r).square().flatten()

def measure(u,v,truth,timed):
 d,r=update(u,v,timed)
 err=tangent(u,truth-u,True)
 bounded=.15*d/(1+(.15*rms(d)/.02).square()).sqrt()
 dot=(err*d.conj()).real.mean(1)
 return torch.stack((r,rms(err).square().flatten(),rms(d).square().flatten(),dot,rms(err-bounded).square().flatten()),1)

for j in (0,4,8,12):
 item=c.bank.bank.source(side,j,ids)
 take,_=c.bank.split(item,groups,8 if side=='wisig' else 4)
 ix=ref.indices(take).reshape(-1,6)[::20].flatten()
 d=item['data']
 y,z,x=d['y'][ix],d['final'][ix],d['y'][3600+ix//6]
 s=ref.channel(side,j,ids,item,ix)
 u=z/rms(z)
 truth=align(x/rms(x)*reference_rotation(x,u),u)
 estimated = torch.cat([r.q.outputs(t,prior,('PWB1',))[0]['PWB1'] for t in y.split(8)])
 for label,t in [('PWB1',estimated)]:
  for timed in (False,True):
   vals=torch.cat([measure(a,b,e,timed) for a,b,e in zip(u.split(12),(t/rms(t)).split(12),truth.split(12),strict=True)])
   assert vals.isfinite().all() and len(vals)==72
   for i,name in enumerate(c.b.VIEWS[1:]):
    out.append([label,timed,name,12,*vals[i::6].mean(0).tolist()])
print(json.dumps(out))
