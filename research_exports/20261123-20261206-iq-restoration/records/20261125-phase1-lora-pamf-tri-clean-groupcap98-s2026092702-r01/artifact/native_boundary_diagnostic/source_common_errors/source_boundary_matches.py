import json
import sys
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from experiments.pamf_lora_main.clean_aperture import ALL_CHIRPS,clean_iq
from experiments.pamf_lora_main.physical import ChirpResponse
from experiments.pamf_lora_main.repair_features import NativeBoundaryPhase

p,out=map(Path,sys.argv[1:])
c=json.loads((p/'contract.json').read_text(encoding='utf-8'))
torch.set_num_threads(2)
f=NativeBoundaryPhase(160)
ref=ChirpResponse(samples=384).chirp
def load(role):
    x=np.load(p/f'{role}_packets.npy',mmap_mode='r',allow_pickle=False)
    with np.load(p/f'{role}_metadata.npz',allow_pickle=False) as m:
        if m['ids'].tolist()!=c['role_ids'][role]:
            raise ValueError('Mismatched fixed source role')
        y,r=m['y'],m['rx_i']
    columns=[]
    with torch.no_grad():
        for i in range(0,len(y),64):
            iq=torch.from_numpy(clean_iq(x[i:i+64],384,ALL_CHIRPS,native_edges=True))
            columns.append(f.features(iq[...,:384],iq[...,384:],ref).numpy())
    return np.concatenate(columns),y,r
a,y,r=load('L_s')
b,t,u=load('V')
scale=a.std(0).clip(1e-5)
a=(a/scale).clip(-100,100)
b=(b/scale).clip(-100,100)
norm=(a*a).sum(1)
hit=[]
matched=[]
with threadpool_limits(limits=3):
    for i in range(0,len(b),384):
        idx=slice(i,i+384)
        d=norm[None,:]-2*(b[idx]@a.T)
        d[u[idx,None]==r[None,:]]=np.inf
        match=y[d.argmin(1)]
        matched.extend(match)
        hit.extend(match==t[idx])
hit=np.asarray(hit)
q={'n':len(hit),'correct':int(hit.sum()),'by_source_rx':[int(hit[u==i].sum()) for i in range(5)]}
np.save(out/'boundary_predictions.npy',np.asarray(matched,dtype=np.int16),allow_pickle=False)
print(q,flush=True)
(out/'source_exact_phase.json').write_text(json.dumps(q,indent=2)+'\n',encoding='utf-8')
