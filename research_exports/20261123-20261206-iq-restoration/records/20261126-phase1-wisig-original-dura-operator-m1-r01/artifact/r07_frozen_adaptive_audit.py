import sys,json
from pathlib import Path
import numpy as np
base=Path('2510044040/CV-SincNet').resolve()
name='20261126-phase1-wisig-original-dura-operator-m1-r01'
sys.path.insert(0,str(base/'releases'/(name+'-release')))
print('ADAPTIVE_PROBE_START',file=sys.stderr,flush=True)
import torch
from experiments.cric_dura_comparison.g_lineage import load
from experiments.cric_dura_comparison.io import read,tensor
from experiments.pamf_action_restore.operators import Action
from experiments.pamf_action_restore.evaluation import probe_error
torch.set_num_threads(4)
r=base/'runs'/name
model,meta=load(r/'G/action/final.pt',read(r/'inputs/source_contract.json'),'LU')
assert (meta['epoch'],meta['updates'])==(20,4940)
print('ADAPTIVE_R07_E20_LOADED',file=sys.stderr,flush=True)
archive=base/'runs/20261019-phase1-restoration-learned-action-source-s2026092701-r07/cache/validation_actions'
sel=np.sort(np.random.default_rng(271397).choice(1800,128,replace=False))
g=torch.Generator().manual_seed(20261125)
p=torch.complex(*torch.randn((2,2,len(sel),256),generator=g))/2**.5
def iq(x): return torch.complex(x[:,0],x[:,1])
def score(path):
 def take(k):
  return tensor(np.load(path/(k+'.npy'),mmap_mode='r',allow_pickle=False)[sel])
 x,k,c,v=[take(n) for n in ('received','kernel','coefficients','variance')]
 table=[]
 with torch.no_grad():
  for j in range(0,len(sel),32):
   s=slice(j,j+32)
   ref=Action(iq(k[s]),iq(c[s,:2]),iq(c[s,2:]))
   _,est,noise=model.estimate(x[s])
   loss=probe_error(est,ref,p[:,s])
   noise_db=(10./np.log(10.))*(noise.log()-v[s].log())
   table.extend(torch.stack((loss,noise_db.abs()),dim=1).tolist())
 return np.asarray(table)
all_rows={}
for q in sorted(archive.iterdir()):
 if q.is_dir() and q.name.startswith('practical_'):
  all_rows[q.name]=score(q)
  print('ADAPTIVE_R07_SCORED',q.name,file=sys.stderr,flush=True)
all_rows['six_practical']=np.concatenate(list(all_rows.values()))
last=json.loads((r/'G/action/training.jsonl').read_text().splitlines()[-1])
out={name:dict(probe_mean=float(a[:,0].mean()),probe_p95=float(np.quantile(a[:,0],.95)),
              noise_median=float(np.median(a[:,1])),noise_p95=float(np.quantile(a[:,1],.95))) for name,a in all_rows.items()}
print(json.dumps(dict(source_physical_rows=len(sel),training_E20=last,results=out)),flush=True)
