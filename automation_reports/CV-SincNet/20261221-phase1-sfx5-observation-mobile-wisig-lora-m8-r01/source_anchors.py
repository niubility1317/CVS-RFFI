import torch
from pathlib import Path
import sfx5_mobile as m
import sfx5_mobile_run as r
import json
torch.set_num_threads(2)
out={}
with torch.no_grad():
 for s in ('lora','wisig'):
  prior=m.core(r.parent(s)).tc.prior
  q=torch.load(str(r.ROOT/s/'pairs0.pt'),mmap=True,map_location='cpu',weights_only=True)
  x=q['data']['y'][::38][:96]
  t=q['data']['z'][::38][:96]
  def stats(a):
   diff=((a-m.phase_fit(t,a))/m.rms(t)).abs().square().mean(-1).sqrt()
   return [float(diff.median()),float(diff.mean()),float(diff.quantile(.95))]
  v=out[s]={'cp':stats(prior.cycle(x)),'o7':stats(prior.base(x))}
  kernel=prior.base.context.kernel
  h=kernel.up.register_forward_hook(lambda m,a,v:torch.zeros_like(v))
  v['o7_short']=stats(prior.base(x))
  h.remove()
print(json.dumps(out))