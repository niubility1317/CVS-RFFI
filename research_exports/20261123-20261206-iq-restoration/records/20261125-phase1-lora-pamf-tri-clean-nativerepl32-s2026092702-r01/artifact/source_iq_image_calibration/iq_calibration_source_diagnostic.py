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
ref_nominal=model.trace.reference.chirp
t=torch.arange(384,device=device)
views={
    'original': (0j,0.),
    'estimate_half': (0j,.5),
    'estimate_full': (0j,1.),
    'estimate_double': (0j,2.),
    'image_005': (.003+.004j,0.),
    'image_005_compensated': (.003+.004j,1.),
}
def estimate_image(z):
    core=z[...,:384]
    centered=core*ref_nominal.conj()
    d=centered[...,1:]*centered[...,:-1].conj()
    w=(d/d.abs().clamp_min(1e-8))[...,24:-24].mean(-1).angle()
    r=(ref_nominal*torch.exp(1j*w[...,None]*t))[...,32:-32]
    a=core[...,32:-32]
    gram=(r*r).mean(-1)
    proj_ref=(a*r.conj()).mean(-1)
    proj_image=(a*r).mean(-1)
    direct=proj_ref-gram.conj()*proj_image
    reflected=proj_image-gram*proj_ref
    coeff=reflected*direct/(direct.abs().square().clamp_min(1e-8))
    std=torch.complex(torch.quantile(coeff.real,.5,dim=1),torch.quantile(coeff.imag,.5,dim=1))
    return std/std.abs().div(.01).clamp_min(1.)

codes={name:[] for name in views}
coef_clean=[]
coef_injected=[]
with torch.no_grad():
    for j in range(0,len(iq),96):
        a=torch.as_tensor(np.array(iq[j:j+96],copy=True),device=device)
        z=torch.complex(a[:,:,0],a[:,:,1])
        synthetic=z+(.003+.004j)*z.conj()
        c=estimate_image(z)
        cs=estimate_image(synthetic)
        coef_clean.append(c.cpu().numpy())
        coef_injected.append(cs.cpu().numpy())
        for name,(injected,strength) in views.items():
            v=a
            if injected or strength:
                x,estimate=(synthetic,cs) if injected else (z,c)
                x=x-strength*estimate[:,None,None]*x.conj()
                norm=x[...,:384].abs().square().mean(dim=(1,2)).sqrt().clamp_min(1e-8)
                x=x/norm[:,None,None]
                v=torch.stack((x.real,x.imag),dim=2)
            codes[name].append(model(v)[0].argmax(1).cpu().numpy())
labels={name:np.concatenate(nums) for name,nums in codes.items()}
base=labels['original']==val
if base.sum()!=frozen['frozen']['correct']:
    raise ValueError('Original source count differs')
results={}
for n,row in labels.items():
    hit=row==val
    results[n]=dict(correct=int(hit.sum()),repaired=int((hit&~base).sum()),lost=int((~hit&base).sum()),
                    by_rx={name:int((hit&(rx==i)).sum()) for i,name in enumerate(tri.SOURCE)})
clean,impaired=np.concatenate(coef_clean),np.concatenate(coef_injected)
record=dict(status='VERIFIED',target_reads=0,n=len(val),results=results,
            real_signal_estimate_abs_quantiles=np.quantile(np.abs(clean),[.1,.5,.9,.99]).tolist(),
            injected_estimate_error_quantiles=np.quantile(np.abs((impaired-clean)-(.003+.004j)),[.5,.9,.99]).tolist())
(output/'source_iq_calibration.json').write_text(json.dumps(record,indent=2)+chr(10),encoding='utf-8')
print(json.dumps(record),flush=True)
