from pathlib import Path
import json
import sys
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from scipy.spatial.distance import cdist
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
            values.append([v.cpu().numpy() for v in (q,raw_logits,align_logits,z,h,edges,aligned[:,0],aligned[:,1:-1].mean(1),aligned[:,-1],raw_features.reshape(len(a),8,-1)[:,0])])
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
pairs=[(38,39),(32,35),(33,34),(31,32),(37,38)]
def features(cs,a,b,part):
    qq,raw,align,phy,hidden,edges,first,middle,tail,raw_first=cs
    packet=(qq[:,b]-qq[:,a]).reshape(-1,1)
    local=np.concatenate((packet,raw[:,:,b]-raw[:,:,a],align[:,:,b]-align[:,:,a]),axis=1)
    if part=='chirp_logits':
        return local
    if part=='physical':
        return phy
    if part=='combined':
        return np.concatenate((local,phy,hidden),axis=1)
    if part=='edge_embedding':
        return np.concatenate((phy,hidden,edges),axis=1)
    if part=='aligned_only':
        return np.concatenate((first,middle,tail,phy),axis=1)
    if part=='mixed_views':
        return np.concatenate((first,middle,tail,raw_first,phy),axis=1)
    if part=='first_middle':
        return np.concatenate((first,middle,phy),axis=1)
    return np.concatenate((first,raw_first,phy),axis=1)

def group(values,a,b):
    q,raw,align,phy,hidden,edges,first,middle,tail,raw_first=values
    return [np.concatenate((raw[:,:,b]-raw[:,:,a],align[:,:,b]-align[:,:,a]),axis=1),
            phy,hidden,first,middle,tail,edges]
basis={}
for tx0,tx1 in pairs:
    a,b=tx0-31,tx1-31
    train=(yl==a)|(yl==b)
    first_train=group(l,a,b)
    full_v=group(v,a,b)
    na,nb=[],[]
    tests=(top2.min(1)==a)&(top2.max(1)==b)&(np.abs(q[:,a]-q[:,b])<=8.)
    for ls,vs in zip(first_train,full_v):
        ls=ls[train]
        scaler=StandardScaler().fit(ls)
        ls=scaler.transform(ls)
        vs=scaler.transform(vs[tests])
        na.append(cdist(ls,ls,'sqeuclidean')/ls.shape[1])
        nb.append(cdist(vs,ls,'sqeuclidean')/ls.shape[1])
    basis[(a,b)]=(tests,yl[train],np.stack(na),np.stack(nb))

records={}
plans=[
 ('edge_weighted',np.array([1,4,1,3,1,1,2])),
 ('mid_weighted',np.array([1,2,1,2,4,2,2])),
 ('physical',np.array([1,3,1,2,2,1,2])),
]
for name,weights in plans:
    for bandwidth in (.75,1.25):
        votes={}
        for (a,b),(m,ly,k1,k2) in basis.items():
            ka=np.average(np.exp(-bandwidth*k1),axis=0,weights=weights)
            kb=np.average(np.exp(-bandwidth*k2),axis=0,weights=weights)
            kernel=SVC(C=3,kernel='precomputed').fit(ka,ly)
            outv=np.zeros(len(m))
            outv[m]=kernel.decision_function(kb)
            votes[(a,b)]=(m,outv)
        for limit in (4.,6.,8.):
            result=baseline.copy()
            for (a,b),(m,vote) in votes.items():
                use=m&(np.abs(q[:,a]-q[:,b])<=limit)
                result[use]=np.where(vote[use]>=0,b,a)
            hit=result==yv
            r=dict(correct=int(hit.sum()),base_correct=int(base.sum()),n=len(hit),
                   repairs=int((hit&~base).sum()),harms=int((~hit&base).sum()))
            records[f'{name}_{bandwidth}_{limit}']=r
            print(name,bandwidth,limit,r,flush=True)
(out/'source_pair_kernels.json').write_text(json.dumps(records,indent=2)+'\n',encoding='utf-8')
