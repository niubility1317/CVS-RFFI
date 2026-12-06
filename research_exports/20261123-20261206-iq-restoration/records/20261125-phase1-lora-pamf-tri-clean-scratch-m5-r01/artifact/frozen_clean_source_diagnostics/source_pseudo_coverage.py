import json
from pathlib import Path
import numpy as np
import torch
from experiments.cric_dura_comparison.bootstrap import activate, numerical_policy
from experiments.pamf_lora_main.tri_clean95 import clean_model, labels
root=Path(r'project:/local_artifacts/20261125-phase1-lora-pamf-tri-clean-scratch-m5-r01')
d=root/'frozen_clean_source_diagnostics'
rt=json.loads((root/'local_runtime.json').read_text(encoding='utf8'))
activate(rt)
numerical_policy()
source=Path(rt['source_root'])
contract=json.loads((source/'contract.json').read_text(encoding='utf8'))
cache=Path(rt['fixed_clean_cache'])/'256'
v,rx=labels(source,contract,'V')
ur=labels(source,contract,'U_s')
rng=np.random.default_rng(748)
iv=np.sort(np.concatenate([rng.choice(np.flatnonzero((v==j)&(rx==i)),32,replace=False) for i in range(5) for j in range(10)]))
iu=np.sort(np.concatenate([rng.choice(np.flatnonzero(ur==i),320,replace=False) for i in range(5)]))
data={r:torch.from_numpy(np.load(cache/f'{r}.npy',mmap_mode='r',allow_pickle=False)[i]) for r,i in [('V',iv),('U_s',iu)]}
results={}
for name,row in [('control',{}),('timefreq256',{'time_frequency':True})]:
    f=clean_model({'scratch':True},root,contract,row,'cpu').eval()
    f.load_state_dict(torch.load(d/f'{name}.pt',map_location='cpu',weights_only=True),strict=True)
    with torch.no_grad():
        pred={}
        for role,x in data.items():
            q=torch.cat([f(b)[0] for b in x.split(16)]).softmax(1)
            prob,cls=q.max(1)
            pred[role]=(prob.numpy(),cls.numpy())
    pc,yc=pred['V'];pu,yu=pred['U_s']
    report={}
    for status,mask in [('TX31_35',v[iv]<5),('TX36_40',v[iv]>=5)]:
        accepted=pc[mask]>=.95
        report[status]={'n_V':int(mask.sum()),'V_coverage':float(accepted.mean()),
                      'V_accuracy_all':float((yc[mask]==v[iv][mask]).mean()),
                      'V_accuracy_accepted':float((yc[mask][accepted]==v[iv][mask][accepted]).mean()) if accepted.any() else None}
    report['U_accepted']=int((pu>=.95).sum())
    report['U_total']=len(pu)
    report['U_pseudo_histogram_accepted']=dict(zip(range(31,41),np.bincount(yu[pu>=.95],minlength=10).tolist()))
    results[name]=report
    print(name,report,flush=True)
(d/'source_pseudo_coverage.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n',encoding='utf8')
