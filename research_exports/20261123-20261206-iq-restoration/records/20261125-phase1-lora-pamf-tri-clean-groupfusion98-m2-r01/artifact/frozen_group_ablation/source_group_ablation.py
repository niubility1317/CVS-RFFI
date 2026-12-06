from pathlib import Path
import json
import sys
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from experiments.cric_dura_comparison.bootstrap import activate,numerical_policy
from experiments.pamf_lora_main import tri_clean95 as tri

home,out=map(Path,sys.argv[1:3])
runtime=json.loads((home/'local_runtime.json').read_text(encoding='utf-8'))
activate(runtime)
numerical_policy()
device='cuda:0'
source=Path(runtime['source_root'])
contract=tri.source_contract(source)

checkpoint=Path(sys.argv[3])
arm=sys.argv[4]
freeze=json.loads((checkpoint/'complete.json').read_text(encoding='utf-8'))
if freeze['status']!='SOURCE_FROZEN' or freeze['seed']!=tri.SEED:
    raise ValueError('Invalid frozen source checkpoint')
if any(freeze[k] for k in ('target_reads','U_truth_reads','satellite_batches')):
    raise ValueError('Unexpected training permission')
model=tri.clean_model({'scratch':True},home,contract,tri.GROUP_FUSION_ROWS[arm],device).eval()
model.load_state_dict(torch.load(checkpoint/'best.pt',map_location=device,weights_only=True),strict=True)
truth,rx=tri.labels(source,contract,'V')
v=np.load(Path(runtime['fixed_clean_cache'])/'384-all8/V.npy',mmap_mode='r',allow_pickle=False)
saved=[]
block=model.group_fusion.fusion
handle=block.register_forward_pre_hook(lambda f,args:saved.append(args[0]))
groups=('chirp_compression','relative_physics','raw_fused','first','middle','tail','edges')
preds={k:[] for k in ('all','no_group_fusion',*groups)}
with torch.no_grad():
    for i in range(0,len(v),64):
        a=torch.from_numpy(np.array(v[i:i+64],copy=True)).to(device)
        saved.clear()
        q=model(a)[0]
        h=saved[0]
        preds['all'].append(q.argmax(1).cpu().numpy())
        full_residual=torch.nn.functional.linear(h,block.weight)
        full_delta=.25*torch.nn.functional.linear(full_residual,model.head.weight)
        preds['no_group_fusion'].append((q-full_delta).argmax(1).cpu().numpy())
        for j,key in enumerate(groups):
            ix=slice(32*j,32*(j+1))
            residual=torch.nn.functional.linear(h[:,ix],block.weight[:,ix])
            delta=.25*torch.nn.functional.linear(residual,model.head.weight)
            preds[key].append((q-delta).argmax(1).cpu().numpy())
handle.remove()
base_hit=np.concatenate(preds['all'])==truth
records={}
for name,data in preds.items():
    hit=np.concatenate(data)==truth
    records[name]=dict(n=len(hit),correct=int(hit.sum()),repairs=int((hit&~base_hit).sum()),
                      harms=int((~hit&base_hit).sum()),
                      by_rx={n:int(hit[rx==i].sum()) for i,n in enumerate(tri.SOURCE)})
    print(name,records[name],flush=True)
(out/(arm+'_ablation.json')).write_text(json.dumps(records,indent=2)+'\n',encoding='utf-8')
