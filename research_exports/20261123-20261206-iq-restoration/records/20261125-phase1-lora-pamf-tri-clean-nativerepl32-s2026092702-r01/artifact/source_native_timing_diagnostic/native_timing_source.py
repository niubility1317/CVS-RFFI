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
from experiments.pamf_lora_main.clean_aperture import ALL_CHIRPS, clean_iq

packets=np.load(source/'V_packets.npy',mmap_mode='r',allow_pickle=False)
if packets.shape!=(12000,8192):
    raise ValueError('Invalid raw source packet shape')
shifts=(0,-1,1,-2,2,-4,4)
raw_index=np.arange(8192)
def positions(shift):
    t=raw_index+shift
    t=np.where(t<0,-t,t)
    return np.where(t>=8192,2*8192-2-t,t)

predictions={}
torch.cuda.synchronize()
with torch.no_grad():
    for shift in shifts:
        indices=positions(shift)
        outcomes=[]
        for j in range(0,len(iq),64):
            v=iq[j:j+64] if not shift else clean_iq(packets[j:j+64][:,indices],384,ALL_CHIRPS,native_edges=True)
            x=torch.as_tensor(np.array(v,copy=True),device=device)
            outcomes.append(model(x)[0].cpu().numpy())
        predictions[shift]=np.concatenate(outcomes)
        print('SOURCE_SHIFT',shift,int((predictions[shift].argmax(1)==val).sum()),flush=True)
direct=predictions[0].argmax(1)==val
if int(direct.sum())!=frozen['frozen']['correct']:
    raise ValueError('Frozen baseline mismatch')
def stat(s):
    hit=s.argmax(1)==val
    return dict(correct=int(hit.sum()),repaired=int((hit&~direct).sum()),lost=int((~hit&direct).sum()),
                by_rx={name:int((hit&(rx==i)).sum()) for i,name in enumerate(tri.SOURCE)})
singly={str(shift):stat(scores) for shift,scores in predictions.items()}
averages={str(width):stat(np.stack([s for shift,s in predictions.items() if abs(shift)<=width]).mean(0))
          for width in (1,2,4)}
result=dict(status='VERIFIED',n=len(val),target_reads=0,physical_native_rate=1000000,
            anchor_has_both_edges=True,shift_samples=list(shifts),single=singly,averaged=averages)
(output/'source_timing.json').write_text(json.dumps(result,indent=2)+chr(10),encoding='utf8')
print(json.dumps(result),flush=True)
