from pathlib import Path
import json
import math
import sys

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import activate, numerical_policy
from experiments.pamf_lora_main import tri_clean95 as tri

home, out=map(Path,sys.argv[1:])
runtime=json.loads((home/'local_runtime.json').read_text(encoding='utf-8'))
activate(runtime)
numerical_policy()
source=Path(runtime['source_root'])
contract=tri.source_contract(source)
truth,rx=tri.labels(source,contract,'V')
v=np.load(Path(runtime['fixed_clean_cache'])/'384-all8'/'V.npy',mmap_mode='r',allow_pickle=False)
state=home/'local-r01/F/phase_anchor'
freeze=json.loads((state/'complete.json').read_text(encoding='utf-8'))
if freeze['seed']!=tri.SEED or freeze['frozen']['n']!=len(truth) or any(freeze[k] for k in ('U_truth_reads','target_reads','satellite_batches')):
    raise ValueError('Unexpected frozen source model')
model=tri.clean_model({'scratch':True},home,contract,tri.ANCHOR_ROWS['phase_anchor'],'cpu').eval()
model.load_state_dict(torch.load(state/'best.pt',map_location='cpu',weights_only=True),strict=True)
t=torch.arange(8,dtype=torch.float32)[:,None]*.001024+torch.arange(384,dtype=torch.float32)[None,:]/384000
modes={'center':(0.,0.),'plus90':(math.pi/2,0.),'plus180':(math.pi,0.),
       'minus90':(-math.pi/2,0.),'low_cfo':(0.,-125.),'high_cfo':(0.,125.)}
ct={}
with torch.no_grad():
    for name,(phase,cfo) in modes.items():
        angle=phase+2*math.pi*cfo*t
        rotate=torch.polar(torch.ones_like(angle),angle)
        q=[]
        for i in range(0,len(v),32):
            a=torch.from_numpy(np.array(v[i:i+32],copy=True))
            if name!='center':
                shifted=torch.complex(a[:,:,0],a[:,:,1])*rotate
                a=torch.stack((shifted.real,shifted.imag),dim=2)
            q.append(model(a)[0].numpy())
        ct[name]=np.concatenate(q)
        print(name,int((ct[name].argmax(1)==truth).sum()),flush=True)
ct['global_phase_average']=np.stack([ct[x] for x in ('center','plus90','plus180','minus90')]).mean(0)
ct['cfo_average']=np.stack([ct[x] for x in ('low_cfo','center','high_cfo')]).mean(0)
base=ct['center'].argmax(1)==truth
records={}
for name,q in ct.items():
    pred=q.argmax(1)
    hits=pred==truth
    pair=np.bincount((10*truth+pred).astype(int),minlength=100).reshape(10,10)
    changes={'repairs':int((hits&~base).sum()),'harms':int((base&~hits).sum())}
    records[name]=dict(correct=int(hits.sum()),n=len(hits),changes=changes,
                       confusion=pair.tolist(),
                       by_rx={k:float(hits[rx==i].mean()) for i,k in enumerate(tri.SOURCE)},
                       per_cell_errors=[[int((~hits&(rx==i)&(truth==j)).sum()) for j in range(10)] for i in range(5)])
    print(name,records[name]['correct'],changes,flush=True)
(out/'source_shift_readout.json').write_text(json.dumps(records,indent=2)+'\n',encoding='utf-8')
