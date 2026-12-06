import importlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

p=Path.cwd()
run=sys.argv[1]
release=p/'releases'/f'{run}-release'
rt=json.loads((release/'runtime.json').read_bytes())
state=json.loads((Path(rt['run_root'])/'state.json').read_bytes())
assert state['status'] in ('SOURCE_SCORED','FORMAL_PREDICTING','PREDICTIONS_FROZEN')
reference=Path(rt['w24_release_root'])
os.chdir(reference)
sys.path.insert(0,str(reference))
package=importlib.import_module('experiments.pamf_lora_main')
package.__path__.append(str(release/'experiments/pamf_lora_main'))
from experiments.pamf_lora_main import w24_joint_pamf as joint
from experiments.pamf_lora_main import w24_native_training as native

def relative_change(data,base,axes):
    numerator=np.mean(np.abs(data-base)**2,axis=axes)
    denominator=np.mean(np.abs(base)**2,axis=axes)
    return np.sqrt(numerator/np.maximum(denominator,1e-12))

def quantile(x):
    return np.quantile(x,[.1,.5,.9]).tolist()

with torch.no_grad():
    device='cuda:0'
    f,g,tracker,contract=native.load_readers(joint,rt,device)
    projector=native.build_projector(tracker,device)
    source=Path(rt['source_root'])
    indices, rx, _=joint.panel(source,contract)
    rows=np.concatenate([np.flatnonzero(rx==r)[:10] for r in np.unique(rx)])
    indices,rx=indices[rows],rx[rows]
    clean=joint.native(source,'V',contract['counts']['V'])[indices]
    target=joint.received_aperture(clean,device)
    result={}
    for view in joint.VIEWS:
        received=np.stack([joint.source_receive(view,(int(i),joint.SOURCE[int(r)],x))
                           for i,r,x in zip(indices,rx,clean,strict=True)])
        inp=joint.received_aperture(received,device)
        result[view]={}
        for mode in native.RUNS[run]:
            recovered=np.concatenate([native.restored_raw(g,b,mode,device) for b in np.array_split(received,5)])
            out=joint.received_aperture(recovered,device)
            ap_diff=(out-inp).square().mean((1,2))
            ap_power=inp.square().mean((1,2))
            center=(ap_diff[...,:384].mean(-1)/ap_power[...,:384].mean(-1).clamp_min(1e-12)).sqrt()
            edge=(ap_diff[...,384:].mean(-1)/ap_power[...,384:].mean(-1).clamp_min(1e-12)).sqrt()
            before=(inp-target).square().mean((1,2,3)).sqrt()
            after=(out-target).square().mean((1,2,3)).sqrt()
            clean_n=joint.tensor(clean.view(np.float32),device).view(torch.complex64)
            out_n=joint.tensor(recovered.view(np.float32),device).view(torch.complex64)
            err=out_n/native.capture_scale(out_n)-clean_n/native.capture_scale(clean_n)
            hidden=projector(err)
            visible=err-hidden
            phase=np.angle(np.sum(received.conj()*recovered,axis=-1))
            result[view][mode]=dict(full_capture_edit=quantile(relative_change(recovered,received,1)),
                                  normalized_W24_center_edit=quantile(center.tolist()),
                                  normalized_W24_edge_edit=quantile(edge.tolist()),
                                  w24_RMSE_reference_before=quantile(before.tolist()),
                                  w24_RMSE_reference_after=quantile(after.tolist()),
                                  visible_error_rms=quantile(visible.abs().square().mean(-1).sqrt().tolist()),
                                  hidden_error_rms=quantile(hidden.abs().square().mean(-1).sqrt().tolist()),
                                  absolute_global_phase_degrees=quantile(np.abs(np.rad2deg(phase))))
print(json.dumps(dict(n_packets=len(rows),target_reads=0,source_truth_reads=0,views=result)))
