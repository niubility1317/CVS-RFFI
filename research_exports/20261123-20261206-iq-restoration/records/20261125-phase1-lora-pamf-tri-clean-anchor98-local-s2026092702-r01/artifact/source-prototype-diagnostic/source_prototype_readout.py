from pathlib import Path
import json
import math
import sys
import numpy as np
import torch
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
    scores,embeddings=[],[]
    with torch.no_grad():
        for i in range(0,len(data),64):
            x=torch.from_numpy(np.array(data[i:i+64],copy=True)).to(device)
            q,h=model(x)
            scores.append(q)
            embeddings.append(h)
    print('SOURCE_ENCODED',role,len(data),flush=True)
    return torch.cat(scores),torch.cat(embeddings)

ql,fl=read_features('L_s')
qv,fv=read_features('V')
qu,fu=read_features('U_s')
yl,rl=[torch.as_tensor(v,device=device) for v in tri.labels(source,contract,'L_s')]
yv,rv=[torch.as_tensor(v,device=device) for v in tri.labels(source,contract,'V')]
ru=torch.as_tensor(tri.labels(source,contract,'U_s'),device=device)
confidence,pseudo=qu.softmax(1).max(1)
keep=confidence>=.97
print('U_HIGH_CONFIDENCE',int(keep.sum()),len(keep),flush=True)
centers=torch.stack([fl[yl==tx].mean(0) for tx in range(10)])
residual=fl-centers[yl]
cov=residual.T@residual/len(residual)
d=fl.shape[1]
eye=torch.eye(d,device=device)
factor=torch.linalg.cholesky(cov+.25*cov.diag().mean()*eye)
def white(f):
    return torch.linalg.solve_triangular(factor,f.T,upper=False).T.contiguous()
def z(q):
    return (q-q.mean(1,keepdim=True))/q.std(1,unbiased=False,keepdim=True).clamp_min(1e-6)
def pooled(prototypes):
    cost=torch.cdist(white(fv),white(prototypes.flatten(0,1))).square()/d
    within=(-2*cost).reshape(len(fv),10,-1)
    return torch.logsumexp(within,dim=2)-math.log(within.shape[2])
parts_l=torch.stack([torch.stack([fl[(yl==c)&(rl==i)].mean(0) for i in range(5)]) for c in range(10)])
parts_u=[]
for c in range(10):
    probes=[]
    for i in range(5):
        m=keep&(pseudo==c)&(ru==i)
        p=parts_l[c,i]
        probes.append(.5*p+.5*fu[m].mean(0) if int(m.sum())>=10 else p)
    parts_u.append(torch.stack(probes))
parts_u=torch.stack(parts_u)
records={}
base=qv.argmax(1)==yv
for name,q in [('core',qv),('centroid',pooled(centers[:,None])),('5_rx_L',pooled(parts_l)),('5_rx_LU',pooled(parts_u))]:
    family=[('alone',q)] if name=='core' else [('alone',q)]+[(str(w),(1-w)*z(qv)+w*z(q)) for w in (.15,.35,.5)]
    for w,s in family:
        h=s.argmax(1)==yv
        rec=dict(n=len(h),correct=int(h.sum()),
                 repairs=int((h&~base).sum()),harms=int((base&~h).sum()),
                 by_rx={n:float(h[rv==i].float().mean()) for i,n in enumerate(tri.SOURCE)},
                 by_tx={str(31+i):float(h[yv==i].float().mean()) for i in range(10)})
        records[name+'_'+w]=rec
        print(name,w,rec['correct'],rec['repairs'],rec['harms'],flush=True)
(out/'source_prototype_readout.json').write_text(json.dumps(records,indent=2)+'\n',encoding='utf-8')
