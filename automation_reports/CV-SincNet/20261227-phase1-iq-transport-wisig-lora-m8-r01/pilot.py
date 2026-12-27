"""Evaluate the cross term between each source clean packet and its two reconstruction errors."""
import sys,json
import torch
import covariance_iq_run as c
import covariance_iq as q
torch.set_num_threads(2)
side=sys.argv[1]
if side=="wisig":
 import rx_run
 rx_run.bind()
ids,groups=c.bank.assignment(side)
w=torch.load(c.ROOT/side/'WNR3/final.pt',map_location='cpu',weights_only=True)
out=[]
for j in (0,4,8,12):
 d,index,_=c.rows(side,j,ids,groups)
 index=index[::4]
 def enc(t):
  return (q.coordinates(t,w['pilot'])[0]-w['mu'])@w['basis']
 clean=enc(d['y'][3600+index])
 for i,name in enumerate(c.b.VIEWS[1:]):
  ix=index*6+i
  a,b=[enc(d['final'][ix+offset]) for offset in (0,1800)]
  avg=(a+b)*.5
  def sq(t):return t.abs().square().sum().item()
  out.append((name,len(index),sq(clean),sq(avg),sq(avg-clean),sq(.5*(a-b)),((avg-clean)*clean.conj()).real.sum().item()))
print(json.dumps(out))
