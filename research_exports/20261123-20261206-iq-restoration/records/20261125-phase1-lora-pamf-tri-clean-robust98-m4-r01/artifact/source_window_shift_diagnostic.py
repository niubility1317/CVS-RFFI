from pathlib import Path
import json
import numpy as np
from scipy.signal import resample_poly
import torch
from experiments.pamf_lora_main import tri_clean95 as tri
from experiments.cric_dura_comparison.bootstrap import activate,numerical_policy

base=Path(r'project:/local_artifacts')
past=base/'20261125-phase1-lora-pamf-tri-clean-full8-m2-r01'
now=base/'20261125-phase1-lora-pamf-tri-clean-robust98-m4-r01'
runtime=json.loads((past/'local_runtime.json').read_text(encoding='utf8'))
activate(runtime)
numerical_policy()
source=Path(runtime['source_root'])
contract=tri.source_contract(source)
y,rx=tri.labels(source,contract,'V')
data=np.load(source/'V_packets.npy',mmap_mode='r',allow_pickle=False)
f=tri.clean_model({'scratch':True},past,contract,tri.EDGE_ROWS['edge_aware384'],'cpu').eval()
f.load_state_dict(torch.load(past/'source-frozen/edge_aware384.pt',
                             weights_only=True,map_location='cpu'),strict=True)
bases=np.arange(8)[:,None]*1024+12-125+np.arange(1250)
def crop(b,offset):
    i=bases+offset
    i=np.where(i<0,-i,i)
    i=np.where(i>=8192,16382-i,i)
    z=resample_poly(b[:,i],up=48,down=125,axis=-1)[...,48:432]
    z=z/np.sqrt(np.mean(np.abs(z)**2,axis=(1,2),keepdims=True))
    return torch.from_numpy(np.stack((z.real,z.imag),axis=2).astype(np.float32))
collect={k:[] for k in ('center','earlier','later','mean3')}
with torch.no_grad():
    for j in range(0,len(y),32):
        b=data[j:j+32]
        scores=[f(crop(b,off))[0] for off in (0,-4,4)]
        for name,q in zip(collect,list(scores)+[sum(scores)/3]):
            collect[name].append(q.argmax(1).numpy())
o={}
for name,parts in collect.items():
    hit=np.concatenate(parts)==y
    o[name]={'correct':int(hit.sum()),'n':len(y),'accuracy':float(hit.mean()),
             'by_rx':{r:float(hit[rx==i].mean()) for i,r in enumerate(tri.SOURCE)}}
    print(name,o[name]['correct'],o[name]['by_rx'],flush=True)
(now/'source_window_shift_diagnostic.json').write_text(json.dumps(o,indent=2)+'\n',encoding='utf8')
