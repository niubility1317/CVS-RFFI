import json
from pathlib import Path
import sys
import numpy as np
import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import unified_source_action_calibration as method

@torch.no_grad()
def run(rt, dataset):
    fit = Path(rt['run_root'])/'source'/dataset
    proof = read(fit/'fit.json')
    method.wave.check_fields(proof,method.fixed_proof(dataset,commit=rt['code_commit']),'Wrong source freeze')
    saved = torch.load(fit/'gain.pt',map_location='cpu',weights_only=True)
    if saved['proof']!=proof:
        raise ValueError('Wrong paired physical source diagnostic weights')
    packets, ids, _, prepare, model, _ = method.bind(rt,dataset)
    model.load_state_dict(saved['weights'],strict=True)
    model.eval().requires_grad_(False)
    used = np.load(fit/'source_positions.npy',allow_pickle=False)
    available = np.setdiff1d(ids,used)
    count, seed = 256, 2026120271
    simulate = method.wave.dualview.inline.native.source_views
    clean, impaired, quiet, chosen = simulate(packets,available,dataset,count=count,seed=seed)
    if len(np.unique(chosen))!=count or np.intersect1d(chosen,used).size:
        raise ValueError('Diagnostic source U must be disjoint from fitted positions')
    values = []
    batch = method.base.ROWS[dataset][2]
    for start in range(0,count,batch):
        s=slice(start,start+batch)
        _, y, scale, coarse, _, _, real, bands, _, action = prepare(method.wave.as_complex(impaired[s]))
        x = method.wave.as_complex(clean[s])/scale
        correction = model.gain['calibration'](y,coarse,real,bands,action)
        calibrated = method.PrecalibratedAction(action,correction)
        power = method.packet_scale(y).square().flatten()
        evaluate = lambda response: (y-response(x)).abs().square().mean(-1)/power
        results=torch.stack((evaluate(action),evaluate(calibrated),correction.abs().square().mean(-1)),dim=-1)
        if not torch.isfinite(results).all():
            raise FloatingPointError('Nonfinite diagnostic')
        values.extend(results.tolist())
    error=np.asarray(values)
    groups={}
    for name,mask in [('clean',quiet),('impaired',~quiet)]:
        v=error[mask]
        groups[name] = dict(count=len(v), nominal_mean=float(v[:,0].mean()),calibrated_mean=float(v[:,1].mean()),
                            improved=int((v[:,1]<v[:,0]).sum()),response_mean_square=float(v[:,2].mean()))
    return dict(dataset=dataset,count=count,source='disjoint lawful U only',seed=seed,target_reads=0,
                true_TX_reads=0,source_checkpoints_unchanged=True,used_in_selection=False,groups=groups)

runtime=method.runtime_for(Path(sys.argv[1]))
print(json.dumps(run(runtime,sys.argv[2])))
