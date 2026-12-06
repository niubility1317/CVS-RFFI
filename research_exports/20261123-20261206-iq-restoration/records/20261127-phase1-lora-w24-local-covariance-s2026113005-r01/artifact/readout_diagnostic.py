import importlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

project = Path.cwd()
name = sys.argv[1]
release = project/'releases'/f'{name}-release'
runtime = json.loads((release/'runtime.json').read_bytes())
reference = Path(runtime['w24_release_root'])
root = Path(runtime['run_root'])
os.chdir(reference)
sys.path.insert(0,str(reference))
package = importlib.import_module('experiments.pamf_lora_main')
package.__path__.append(str(release/'experiments'/'pamf_lora_main'))
from experiments.pamf_lora_main import w24_joint_pamf as joint
from experiments.pamf_lora_main.w24_formal import coordinates

assert name == joint.RUN_COV
device = 'cuda:0'

def rms(x):
    return x.square().mean(dim=(1,2,3)).sqrt()

def quantiles(x):
    return torch.quantile(x.flatten(),x.new_tensor([.1,.5,.9])).tolist()

def signed_relative(a,b):
    a, b = a.flatten(1), b.flatten(1)
    return (a*b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-12)

with torch.no_grad():
    contract, f0, g0, tracker = joint.boot(runtime,device)
    parent = joint.continuation_parent(runtime,contract,f0,g0,device,joint.RUN_STRONG)
    models = {arm:joint.load_row(root,arm,contract,f0,parent,device)[0] for arm in joint.COV_ARMS}
    source = Path(runtime['source_root'])
    idx, rx, _ = joint.panel(source,contract)
    select = np.concatenate([np.flatnonzero(rx==r)[:10] for r in np.unique(rx)])
    idx, rx = idx[select], rx[select]
    assert len(idx) == 50
    raw = joint.native(source,'V',contract['counts']['V'])[idx]
    views = {}
    for view in joint.VIEWS:
        rows = np.stack([joint.source_receive(view,(int(i),joint.SOURCE[int(r)],x))
                         for i,r,x in zip(idx,rx,raw,strict=True)])
        inp = joint.received_aperture(rows,device)
        center = inp[...,:384]
        parent_delta = joint.recovered(parent,tracker,inp)[...,:384] - center
        y, phase, _, scale = coordinates(tracker,center)
        power = rms(center).clamp_min(1e-12)
        cues = {}
        views[view] = {}
        for arm,model in models.items():
            cues[arm] = model.observation_state(y,None) - y
            out = joint.recovered(model,tracker,inp)
            assert torch.equal(out[...,384:],inp[...,384:])
            edit = out[...,:384] - center - parent_delta
            complex_edit = torch.view_as_complex(edit.permute(0,1,3,2).contiguous())
            fft = torch.fft.fft(complex_edit / (phase * scale),norm='ortho')
            band_share = fft[...,model.detail_bins].abs().square().sum((1,2)) / fft.abs().square().sum((1,2)).clamp_min(1e-12)
            views[view][arm] = dict(edit_relative_RMS=quantiles(rms(edit)/power),
                                    edit_cosine_with_parent=quantiles(signed_relative(edit,parent_delta)),
                                    registered_band_edit_fraction=quantiles(band_share),
                                    cue_relative_RMS=quantiles(cues[arm].abs().square().mean((1,2)).sqrt()))
        d,c = joint.COV_ARMS
        views[view]['additional_cross_chirp_cue_relative_RMS'] = quantiles(
            (cues[c]-cues[d]).abs().square().mean((1,2)).sqrt())
print(json.dumps(dict(n_packets=50,measurements=views,target_reads=0,source_truth_reads=0,
                      physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'))))
