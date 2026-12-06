from pathlib import Path
import json
import numpy as np
import torch
from experiments.cric_dura_comparison.bootstrap import activate,numerical_policy
from experiments.pamf_lora_main import tri_clean95 as tri

base=Path(r'project:/local_artifacts')
job=base/'20261125-phase1-lora-pamf-tri-clean-robust98-m4-r01'
src=base/'20261125-phase1-lora-pamf-tri-clean-headphase98-local-s2026092702-r01'
rt=json.loads((src/'local_runtime.json').read_text(encoding='utf8'))
activate(rt)
numerical_policy()
record=src/'local-r01/F/first_phase'
meta=json.loads((record/'complete.json').read_text(encoding='utf8'))
if meta['status']!='SOURCE_FROZEN' or meta['target_reads'] or meta['seed']!=tri.SEED:
    raise ValueError('Unexpected source checkpoint')
source=Path(rt['source_root'])
contract=tri.source_contract(source)
y,rx=tri.labels(source,contract,'V')
a=np.load(Path(rt['fixed_clean_cache'])/'384-all8/V.npy',mmap_mode='r',allow_pickle=False)
f=tri.clean_model({'scratch':True},src,contract,tri.PHASE_ROWS['first_phase'],'cpu').eval()
f.load_state_dict(torch.load(record/'best.pt',weights_only=True,map_location='cpu'),strict=True)
raw=[]
h=f.raw.register_forward_hook(lambda m,i,o:raw.append(o[0]))
pred={x:[] for x in (0.,.25,.5,.75,1.,1.25)}
with torch.no_grad():
    for i in range(0,len(y),32):
        q=f(torch.from_numpy(np.array(a[i:i+32],copy=True)))[0]
        p=raw.pop()
        for alpha,part in pred.items():
            part.append((q+(alpha-1)*p).argmax(1).numpy())
h.remove()
out={}
for s,part in pred.items():
    hit=np.concatenate(part)==y
    out[str(s)]={'n':len(y),'correct':int(hit.sum()),'accuracy':float(hit.mean()),
        'by_rx':{r:float(hit[rx==j].mean()) for j,r in enumerate(tri.SOURCE)}}
    print(s,out[str(s)]['correct'],out[str(s)]['by_rx'],flush=True)
(job/'source_raw_readout_scale.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
