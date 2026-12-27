"""Descriptive development overlap between frozen re-entry and additive-noise edits."""
import sys,json,os
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import fixed_bias_run as f
from score_lcd6_shared import HISTORY,validate,load
from bindings import SIM,VIEWS,SPLITS,RUNS
side=sys.argv[1]
sys.path.insert(0,str(SIM))
from experiments.pamf_lora_main.data import TARGET
groups=SPLITS if side=='wisig' else dict.fromkeys(TARGET,2000)
inputs={**f.dev.BASES,'OPR3':RUNS/'20261227-phase1-iq-oddprobe-wisig-lora-m8-r01','CMX3':RUNS/'20261227-phase1-iq-cycleblend-wisig-lora-m8-r01','FPR1':f.ROOT,'FPR3':f.ROOT}
scores={}
for k,d in inputs.items():
 loc=d/side/k
 arr,current=validate(loc,side,k,groups)
 if not scores:raw,ids=arr[:,:,0],current
 assert all(np.array_equal(current[g],ids[g]) for g in groups) and np.array_equal(raw,arr[:,:,0])
 scores[k]=arr[:,:,1]
_,labels,_=load(loc,side,k,HISTORY/'official-target.zip' if side=='lora' else None)
hit={k:a==labels[None] for k,a in scores.items()}
for k,d in inputs.items():
 metrics=f.b.read(d/side/k/'metrics.json')['summary']
 assert all(int(hit[k][i].sum())==metrics[name]['restored']['correct'] for i,name in enumerate(VIEWS))
rows=[]
def count(t):return int(t.sum())
for k in ('FPR1','FPR3'):
 for ref in ('OPR3','CMX3'):
  for j,name in enumerate((*VIEWS,'six')):
   idx=slice(1,None) if name=='six' else slice(j,j+1)
   a,b,c=hit['BTL1'][idx],hit[k][idx],hit[ref][idx]
   rows.append(dict(side=side,view=name,key=k,ref=ref,
     exclusive_gain=count(~a&b&~c),shared_gain=count(~a&b&c),ref_only_gain=count(~a&~b&c),
     exclusive_harm=count(a&~b&c),shared_harm=count(a&~b&~c),ref_only_harm=count(a&b&~c),
     correct_gain=count(~a&b),harm=count(a&~b)))
print(json.dumps(rows))
