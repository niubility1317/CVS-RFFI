from pathlib import Path
import json
import sys
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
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
truth,rx=tri.labels(source,contract,'V')
v=np.load(Path(runtime['fixed_clean_cache'])/'384-all8'/'V.npy',mmap_mode='r',allow_pickle=False)
slices=[]
with torch.no_grad():
    for i in range(0,len(v),64):
        a=torch.from_numpy(np.array(v[i:i+64],copy=True)).to(device)
        tr,drift=model.trace(a,with_drift=True)
        z=torch.complex(tr[:,:,0],tr[:,:,1])
        dc=z.mean(-1,keepdim=True)
        power=dc.abs().square().squeeze(-1).clamp_min(1e-8)
        noise=(z-dc).abs().square().mean(-1).clamp_min(1e-8)
        snr=10*(power/noise).log10()
        q,_=model(a)
        top=q.topk(2,dim=1).values
        iq=torch.complex(a[:,:,0],a[:,:,1])
        rms=iq.abs().square().mean(-1).clamp_min(1e-8).sqrt().log()
        peak=iq.abs().amax(-1)
        papr=20*(peak.clamp_min(1e-5).log()-rms)/np.log(10)
        metrics=torch.stack((snr[:,0],snr[:,1:-1].median(1).values,snr[:,-1],
            rms[:,0]-rms[:,1:-1].mean(1),rms[:,-1]-rms[:,1:-1].mean(1),
            drift.std(1,unbiased=False),drift[:,0].abs(),papr[:,0],papr[:,1:-1].mean(1),
            top[:,0]-top[:,1]),dim=1)
        slices.append((q.argmax(1).cpu().numpy(),metrics.cpu().numpy()))
pred=np.concatenate([x for x,_ in slices])
quality=np.concatenate([x for _,x in slices],axis=0)
hit=pred==truth
names=['first_snr_db','mid_snr_db','tail_snr_db','first_log_rms','tail_log_rms',
       'std_rel_cfo_hz','first_rel_cfo_hz','first_papr_db','mid_papr_db','logit_margin']
masks={'all':np.ones(len(v),dtype=bool),'rtl':rx==tri.SOURCE.index('rtl_1')}
for a,b in ((38,39),(32,35),(33,34)):
    masks[f'{a}_{b}']=np.isin(truth,(a-31,b-31))
    masks[f'{a}_{b}_other_rx']=np.isin(truth,(a-31,b-31))&~masks['rtl']
out_data={}
for name,mask in masks.items():
    fail=~hit[mask]
    q=quality[mask]
    info={k:dict(error_median=float(np.median(q[fail,i])),correct_median=float(np.median(q[~fail,i])),
                 error_auc=float(roc_auc_score(fail,q[:,i]))) for i,k in enumerate(names)}
    out_data[name]={'n':int(mask.sum()),'errors':int(fail.sum()),'evidence':info}
    print(name,mask.sum(),fail.sum(),[(k,round(v['error_auc'],3)) for k,v in info.items()],flush=True)
(out/'source_quality_readout.json').write_text(json.dumps(out_data,indent=2)+'\n',encoding='utf-8')
