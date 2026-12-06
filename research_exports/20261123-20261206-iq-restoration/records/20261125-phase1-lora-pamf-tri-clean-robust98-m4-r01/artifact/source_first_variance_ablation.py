from pathlib import Path
import json
import numpy as np
import torch
import torch.nn.functional as F
from experiments.pamf_lora_main import tri_clean95 as tri
from experiments.cric_dura_comparison.bootstrap import activate,numerical_policy

root=Path(r'project:/local_artifacts')
previous=root/'20261125-phase1-lora-pamf-tri-clean-full8-m2-r01'
this=root/'20261125-phase1-lora-pamf-tri-clean-robust98-m4-r01'
runtime=json.loads((previous/'local_runtime.json').read_text(encoding='utf8'))
activate(runtime)
numerical_policy()
source=Path(runtime['source_root'])
contract=tri.source_contract(source)
labels,rx=tri.labels(source,contract,'V')
data=np.load(previous/'local-r01/clean_cache/384-all8/V.npy',mmap_mode='r',allow_pickle=False)
model=tri.clean_model({'scratch':True},previous,contract,tri.EDGE_ROWS['edge_aware384'],'cpu').eval()
model.load_state_dict(torch.load(previous/'source-frozen/edge_aware384.pt',
                                 weights_only=True,map_location='cpu'),strict=True)
edge_inputs=[]
edge_outputs=[]
spectral=[]
encoded=[]
hooks=[model.edge_features.register_forward_pre_hook(lambda _,x:edge_inputs.append(x[0])),
       model.edge_features.register_forward_hook(lambda _,x,y:edge_outputs.append(y)),
       model.time_frequency.register_forward_hook(lambda _,x,y:spectral.append(y)),
       model.encoder.register_forward_hook(lambda _,x,y:encoded.append(y))]
modes={k:[] for k in ('full','first_half','first_std_01','first_std_05','first_std_25')}
with torch.no_grad():
    for i in range(0,len(data),32):
        x=torch.from_numpy(np.array(data[i:i+32],copy=True))
        q=model(x)[0]
        e=edge_outputs.pop()
        spec=spectral.pop()
        e0,e1=edge_inputs.pop().split(160,dim=1)
        def drop_edge(first,last):
            new=model.edge_features(torch.cat((first,last),dim=1))
            edge_outputs.pop()
            edge_inputs.pop()
            return q+0.1*F.linear(new-e,model.head.weight)
        middle=encoded.pop().reshape(len(x),8,160)[:,1:-1]
        var=middle.var(dim=1,unbiased=False)
        variants={'full':q,'first_half':drop_edge(e0,torch.zeros_like(e1))}
        for name,floor in (('first_std_01',.01),('first_std_05',.05),('first_std_25',.25)):
            variants[name]=drop_edge(e0*(var+floor).rsqrt(),torch.zeros_like(e1))
        for name,logits in variants.items():
            modes[name].append(logits.argmax(1).numpy())
for hook in hooks:hook.remove()
out={}
for name,items in modes.items():
    prediction=np.concatenate(items)
    ok=prediction==labels
    per={n:float(ok[rx==i].mean()) for i,n in enumerate(tri.SOURCE)}
    out[name]={'correct':int(ok.sum()),'n':len(ok),'accuracy':float(ok.mean()),'by_rx':per}
    print(name,round(100*out[name]['accuracy'],3),[round(100*z,2) for z in per.values()],flush=True)
(this/'source_first_variance_ablation.json').write_text(json.dumps({'n':len(labels),'source_only':True,'results':out},
    indent=2)+'\n',encoding='utf8')
