"""Compare a frozen local PAMF model with its native boundary contribution removed."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import activate, numerical_policy
from experiments.pamf_lora_main import tri_clean95 as tri

artifact, output = map(Path, sys.argv[1:])
runtime = json.loads((artifact/'local_runtime.json').read_text(encoding='utf-8'))
if not runtime['scratch'] or not runtime['local_only'] or not runtime['nativeboundary_study']:
    raise ValueError('Unexpected model provenance')
activate(runtime)
numerical_policy()
torch.set_num_threads(4)
source = Path(runtime['source_root'])
contract = tri.source_contract(source)
checkpoint_dir = artifact/'local-r01/F/phase_nativeboundary'
frozen = json.loads((checkpoint_dir/'complete.json').read_text(encoding='utf-8'))
if (frozen['status'], frozen['seed'], frozen['frozen']['n']) != ('SOURCE_FROZEN', tri.SEED, 12000):
    raise ValueError('Unexpected freeze')
if any(frozen[k] for k in ('target_reads', 'U_truth_reads', 'satellite_batches')):
    raise ValueError('Unexpected training permission')
val, rx = tri.labels(source, contract, 'V')
iq = np.load(artifact/'local-r01/clean_cache/384-all8-nativeedges/V.npy',
             mmap_mode='r', allow_pickle=False)
if iq.shape != (12000, 8, 2, 408):
    raise ValueError('Unexpected source identity or input shape')

device = torch.device('cuda:0')
model = tri.clean_model(runtime, artifact, contract, tri.NATIVE_BOUNDARY_ROWS['phase_nativeboundary'], device)
model.load_state_dict(torch.load(checkpoint_dir/'best.pt', map_location=device, weights_only=True), strict=True)
model.eval()
def center_image_proxy(x, nominal):
    z=x[:, :, 0, :384]+1j*x[:, :, 1, :384]
    b=z*nominal.conj()
    d=b[...,1:]*b[...,:-1].conj()
    angle=np.angle((d/np.abs(d).clip(1e-8))[...,24:-24].mean(-1))
    ref=nominal*np.exp(1j*angle[...,None]*np.arange(384))
    a=z[...,32:-32]
    r=ref[...,32:-32]
    g=(r*r).mean(-1)
    pr=(a*r.conj()).mean(-1)
    pi=(a*r).mean(-1)
    direct=pr-g.conj()*pi
    image=pi-g*pr
    return np.median(np.abs(image)/np.abs(direct).clip(1e-6),axis=1)

original=11777
nominal=model.trace.reference.chirp.cpu().numpy()
ratios=np.concatenate([center_image_proxy(iq[i:i+96],nominal) for i in range(0,len(iq),96)])
proxy={}
for index, name in enumerate(tri.SOURCE):
    group=ratios[rx==index]
    proxy[name]=dict(n=len(group), quartiles=np.quantile(group,[.1,.5,.75,.9,.95]).tolist(),
                     medians_by_tx=[float(np.median(ratios[(rx==index)&(val==t)])) for t in range(10)])
variants=(('original',0.,0.),('real001',.001,0.),('real0025',.0025,0.),('imag0025',0.,.0025),
          ('real005',.005,0.),('imag005',0.,.005),('real01',.01,0.),('imag01',0.,.01))
rows={}
with torch.no_grad():
    for key, re, im in variants:
        out=[]
        for j in range(0,len(iq),96):
            a=torch.as_tensor(np.array(iq[j:j+96],copy=True),device=device)
            if re or im:
                i,q=a[:,:,0],a[:,:,1]
                out_i=(1+re)*i+im*q
                out_q=im*i+(1-re)*q
                rms=(out_i[...,:384].square()+out_q[...,:384].square()).mean(dim=(1,2)).sqrt()
                a=torch.stack((out_i,out_q),dim=2)/rms[:,None,None,None]
            out.append(model(a)[0].argmax(1).cpu().numpy())
        codes=np.concatenate(out)
        hit=codes==val
        if key=='original':
            if int(hit.sum())!=original:
                raise ValueError('Original prediction count differs')
            baseline=hit.copy()
        rows[key]=dict(correct=int(hit.sum()),lost=int((baseline&~hit).sum()),
                       corrected=int((~baseline&hit).sum()),
                       by_rx={n:int((hit&(rx==idx)).sum()) for idx,n in enumerate(tri.SOURCE)})
        print(key,rows[key],flush=True)
record=dict(status='VERIFIED',n=len(val),target_reads=0,receiver_source_proxy=proxy,source_sensitivity=rows)
(output/'source_iq_image_probe.json').write_text(json.dumps(record,indent=2)+chr(10),encoding='utf-8')
