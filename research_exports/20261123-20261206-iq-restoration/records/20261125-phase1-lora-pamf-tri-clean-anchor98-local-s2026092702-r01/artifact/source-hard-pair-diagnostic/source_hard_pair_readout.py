from pathlib import Path
import json
import sys
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from experiments.cric_dura_comparison.bootstrap import activate,numerical_policy
from experiments.pamf_lora_main import tri_clean95 as tri

home,out=map(Path,sys.argv[1:])
runtime=json.loads((home/'local_runtime.json').read_text(encoding='utf-8'))
activate(runtime)
numerical_policy()
device='cuda:0'
source=Path(runtime['source_root'])
contract=tri.source_contract(source)
checkpoint=home/'local-r01/F/phase_anchor'
freeze=json.loads((checkpoint/'complete.json').read_text(encoding='utf-8'))
assert freeze['seed']==tri.SEED and freeze['status']=='SOURCE_FROZEN'
assert not any(freeze[k] for k in ('U_truth_reads','target_reads','satellite_batches'))
model=tri.clean_model({'scratch':True},home,contract,tri.ANCHOR_ROWS['phase_anchor'],device).eval()
model.load_state_dict(torch.load(checkpoint/'best.pt',map_location=device,weights_only=True),strict=True)

def read_features(role):
    cache=Path(runtime['fixed_clean_cache'])/'384-all8'
    data=np.load(cache/f'{role}.npy',mmap_mode='r',allow_pickle=False)
    values=[]
    with torch.no_grad():
        for i in range(0,len(data),64):
            a=torch.from_numpy(np.array(data[i:i+64],copy=True)).to(device)
            raw_features=model.raw.encoder.features(a.flatten(0,1))
            raw_logits=model.raw.encoder.classify_features(raw_features).reshape(len(a),8,10)
            trace,phase,physics=model.trace(a,with_packet_physics=True)
            aligned=model.encoder(trace.flatten(0,1)).reshape(len(a),8,-1)
            align_logits=model.head(aligned)
            q,h=model(a)
            z=torch.cat((phase,physics),dim=1)
            edges=torch.cat((aligned[:,0]-aligned[:,1:-1].mean(1),
                             aligned[:,-1]-aligned[:,1:-1].mean(1)),dim=1)
            values.append([v.cpu().numpy() for v in (q,raw_logits,align_logits,z,h,edges)])
    print('SOURCE_ENCODED',role,len(data),flush=True)
    return [np.concatenate(v) for v in zip(*values)]

l=read_features('L_s')
v=read_features('V')
yl,rl=tri.labels(source,contract,'L_s')
yv,rv=tri.labels(source,contract,'V')
q=v[0]
baseline=q.argmax(1)
top2=np.argsort(q,axis=1)[:,-2:]
base=baseline==yv
pairs=[(38,39),(32,35),(33,34)]
def features(cs,a,b,part):
    qq,raw,align,phy,hidden,edges=cs
    packet=(qq[:,b]-qq[:,a]).reshape(-1,1)
    local=np.concatenate((packet,raw[:,:,b]-raw[:,:,a],align[:,:,b]-align[:,:,a]),axis=1)
    if part=='chirp_logits':
        return local
    if part=='physical':
        return phy
    if part=='combined':
        return np.concatenate((local,phy,hidden),axis=1)
    return np.concatenate((phy,hidden,edges),axis=1)

records={}
for part in ('chirp_logits','physical','combined','edge_embedding'):
    classifiers={}
    for tx0,tx1 in pairs:
        a,b=tx0-31,tx1-31
        train=(yl==a)|(yl==b)
        pipe=make_pipeline(StandardScaler(),LogisticRegression(C=.05,max_iter=600))
        pipe.fit(features(l,a,b,part)[train],yl[train])
        classifiers[(tx0,tx1)]=pipe.predict(features(v,a,b,part))
    for margin in (1.,2.,4.,float('inf')):
        result=baseline.copy()
        per_pair={}
        for tx0,tx1 in pairs:
            a,b=tx0-31,tx1-31
            mask=(top2.min(axis=1)==a)&(top2.max(axis=1)==b)&(np.abs(q[:,a]-q[:,b])<margin)
            result[mask]=classifiers[(tx0,tx1)][mask]
            per_pair[str((tx0,tx1))]=dict(eligible=int(mask.sum()),swaps=int((baseline[mask]!=result[mask]).sum()),
                 repairs=int(((result==yv)&~base&mask).sum()),harms=int(((result!=yv)&base&mask).sum()))
        hits=result==yv
        records[f'{part}_{margin}']=dict(n=len(yv),base_correct=int(base.sum()),correct=int(hits.sum()),
            repairs=int((hits&~base).sum()),harms=int((~hits&base).sum()),pairs=per_pair,
            by_rx={n:float(hits[rv==i].mean()) for i,n in enumerate(tri.SOURCE)})
        print(part,margin,records[f'{part}_{margin}']['correct'],flush=True)
(out/'source_hard_pair_readout.json').write_text(json.dumps(records,indent=2)+'\n',encoding='utf-8')
