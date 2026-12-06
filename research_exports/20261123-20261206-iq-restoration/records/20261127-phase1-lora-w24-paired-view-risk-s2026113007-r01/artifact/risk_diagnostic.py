import importlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

project=Path.cwd()
run=sys.argv[1]
release=project/'releases'/f'{run}-release'
runtime=json.loads((release/'runtime.json').read_bytes())
reference=Path(runtime['w24_release_root'])
root=Path(runtime['run_root'])
state=json.loads((root/'state.json').read_bytes())
assert state['status'] in ('SOURCE_SCORED','FORMAL_PREDICTING','PREDICTIONS_FROZEN')
os.chdir(reference)
sys.path.insert(0,str(reference))
package=importlib.import_module('experiments.pamf_lora_main')
package.__path__.append(str(release/'experiments/pamf_lora_main'))
from experiments.pamf_lora_main import w24_joint_pamf as joint

device='cuda:0'
assert run==joint.RUN_VIEW
with torch.no_grad():
    contract, f0, g0, tracker=joint.boot(runtime,device)
    parent=joint.continuation_parent(runtime,contract,f0,g0,device,joint.RUN_STRONG)
    models={joint.STRONG:parent,**{arm:joint.load_row(root,arm,contract,f0,parent,device)[0]
                                  for arm in joint.VIEW_ARMS}}
    source=Path(runtime['source_root'])
    idx, _, ids=joint.panel(source,contract)
    assert len(idx)==300
    with np.load(source/'V_metadata.npz',allow_pickle=False) as metadata:
        assert metadata['ids'][idx].tolist()==list(ids)
        targets=metadata['y'][idx]
    raw=joint.native(source,'V',contract['counts']['V'])[idx]
    perturb=importlib.import_module('lora_wide_dura_archive.dura_w24_model').condition_waveforms
    draws=joint.StrongSourceMix(perturb,torch.Generator(device=device).manual_seed(2026113052),device,enabled=True)
    generic_rng=torch.Generator(device=device).manual_seed(2026113051)
    completed={k:[] for k in models}
    hit={k:[] for k in models}
    for offset in range(0,len(raw),16):
        n=min(16,len(raw)-offset)
        batch=joint.tensor(raw[offset:offset+n].view(np.float32),device).view(torch.complex64)
        batch=batch/batch.abs().square().mean(-1,keepdim=True).clamp_min(1e-12).sqrt()
        label=joint.tensor(targets[offset:offset+n],device).long()
        two=torch.cat([draws(batch.unflatten(-1,(8,1024)),generic_rng).flatten(-2) for _ in (0,1)])
        observed,_=joint.normalize_aperture(tracker.aperture(two))
        for key,g in models.items():
            iq=joint.recovered(g,tracker,observed)
            assert torch.equal(iq[...,384:],observed[...,384:])
            pred=f0(iq)[0]
            completed[key].append(F.cross_entropy(pred,label.repeat(2),reduction='none').reshape(2,n))
            hit[key].append((pred.argmax(-1)==label.repeat(2)).reshape(2,n))
    rows={}
    for arm in models:
        ce=torch.cat(completed[arm],dim=1)
        correct=torch.cat(hit[arm],dim=1)
        gap=(ce[0]-ce[1]).abs()
        harder_weight=.5 + joint.VIEW_TILT*((gap / joint.VIEW_TEMPERATURE).sigmoid()-.5)
        rows[arm]=dict(avg_ce=float(ce.mean()),hard_ce=float(ce.max(0).values.mean()),
            abs_gap_mean=float(gap.mean()),n_views_correct=int(correct.sum()),n_both_correct=int(correct.all(0).sum()),
            harder_weight_mean=float(harder_weight.mean()),
            harder_weight_p10_median_p90=torch.quantile(harder_weight,gap.new_tensor([.1,.5,.9])).tolist())
print(json.dumps(dict(physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],target_reads=0,n_packets=300,n_views=600,
                      strong=int(draws.selected),draw_seeds=[2026113051,2026113052],rows=rows)))
