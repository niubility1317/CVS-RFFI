from pathlib import Path
import json
import sys
import numpy as np
import torch
from experiments.cric_dura_comparison.bootstrap import activate,numerical_policy
from experiments.pamf_lora_main import tri_clean95 as tri

root=Path(r'project:/local_artifacts')
job=root/'20261125-phase1-lora-pamf-tri-clean-robust98-m4-r01'
refs=Path(sys.argv[1])
runtime=json.loads((job/'local_runtime.json').read_text(encoding='utf8'))
activate(runtime)
numerical_policy()
source=Path(runtime['source_root'])
contract=tri.source_contract(source)
role=tri.labels(source,contract,'V')
y,rx=role
data=np.load(Path(runtime['fixed_clean_cache'])/'384-all8/V.npy',mmap_mode='r',allow_pickle=False)
rows=tri.ROBUST_ROWS|tri.PHASE_ROWS
keys=['control','spectral_edges','joint_rx','spectral_joint_rx','first_phase','first_edge']
score={}
for name in keys:
    path=refs/f'{name}.pt'
    if not path.is_file():
        continue
    meta=json.loads((refs/f'{name}.json').read_text(encoding='utf8'))
    if (meta['status']!='SOURCE_FROZEN' or meta['seed']!=tri.SEED
          or meta['initialization']!='random_seed' or meta['frozen']['n']!=12000
          or any(meta[k] for k in ('U_truth_reads','target_reads','satellite_batches'))):
        raise ValueError(f'{name} source provenance differs')
    f=tri.clean_model({'scratch':True},job,contract,rows[name],'cpu').eval()
    f.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    q=[]
    with torch.no_grad():
        for i in range(0,len(data),32):
            q.append(f(torch.from_numpy(np.array(data[i:i+32],copy=True)))[0].numpy())
    score[name]=np.concatenate(q)
    print(name,int((score[name].argmax(1)==y).sum()),flush=True)
out={}
def report(name,q):
    hit=q.argmax(1)==y
    rates={r:float(hit[rx==i].mean()) for i,r in enumerate(tri.SOURCE)}
    out[name]={'n':len(y),'correct':int(hit.sum()),'accuracy':float(hit.mean()),'by_rx':rates}
    print('V',name,out[name]['correct'],rates,flush=True)
for name in score:
    report(name,score[name])
primary=[score[name] for name in tri.ROBUST_ROWS if name in score]
if len(primary)==len(tri.ROBUST_ROWS):
    report('robust_average',np.stack(primary).mean(0))
for base,other in [('joint_rx','first_phase'),('first_edge','first_phase')]:
    if base in score and other in score:
        for mixing in (.25,.5,.75):
            report(f'{base}+{other}:{mixing:.2f}',(1-mixing)*score[base]+mixing*score[other])
(refs/'source_ensemble_counts.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
