import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
from time import perf_counter_ns
from experiments.osr import support_influence, pair_interaction, cohort_agreement as old
import numpy as np,csv
from pathlib import Path as P
import sys
old_file,new_file,f=map(P,sys.argv[1:])
with np.load(new_file,allow_pickle=False) as state:
 version=str(state["version"])
new,label={support_influence.VERSION:(support_influence,'r68_ms'),
           pair_interaction.VERSION:(pair_interaction,'r69_ms')}[version]
model1=old.Membership.load(old_file)
model2=new.Membership.load(new_file)
np.testing.assert_array_equal(model1.gate.x,model2.gate.x)
for m in (model1,model2):m.verify_one(m.gate.x[0,0],space=new.SPACE)
t=np.zeros((26,2))
for i in range(26):
 for k in ([0,1] if i%2==0 else [1,0]):
  model=(model1,model2)[k]
  a=perf_counter_ns()
  z=model.verify_one(model.gate.x[i,0],space=new.SPACE)
  t[i,k]=(perf_counter_ns()-a)/1.e6
print('median p95',np.percentile(t,[50,95],axis=0),'median paired',np.median(t[:,1]-t[:,0]))
with f.open('x',encoding='utf-8-sig',newline='') as stream:
 w=csv.writer(stream,lineterminator='\n')
 w.writerow(['support_ordinal','r65_ms',label,'delta_ms'])
 w.writerows([i+1,a,b,b-a] for i,(a,b) in enumerate(t))