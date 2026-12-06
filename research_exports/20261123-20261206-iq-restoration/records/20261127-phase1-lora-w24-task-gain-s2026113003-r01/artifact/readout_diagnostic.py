"""Report actual source W24 IQ readout gain after checkpoint freeze."""
import importlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

project=Path.cwd()
name=sys.argv[1]
release=project/'releases'/f'{name}-release'
runtime=json.loads((release/'runtime.json').read_bytes())
reference=Path(runtime['w24_release_root'])
root=Path(runtime['run_root'])
os.chdir(reference)
sys.path.insert(0,str(reference))
package=importlib.import_module('experiments.pamf_lora_main')
package.__path__.append(str(release/'experiments'/'pamf_lora_main'))
from experiments.pamf_lora_main import w24_joint_pamf as joint
from experiments.pamf_lora_main.dura_repair import complex_iq
from experiments.pamf_lora_main.w24_formal import coordinates

assert name==joint.RUN_GAIN
device='cuda:0'
with torch.no_grad():
    contract, f0, g0, tracker=joint.boot(runtime,device)
    parent=joint.continuation_parent(runtime,contract,f0,g0,device,joint.RUN_STRONG)
    models={arm:joint.load_row(root,arm,contract,f0,parent,device)[0] for arm in joint.GAIN_ARMS}
    source=Path(runtime['source_root'])
    idx, rx, _=joint.panel(source,contract)
    select=np.concatenate([np.flatnonzero(rx==r)[:10] for r in np.unique(rx)])
    idx,rx=idx[select],rx[select]
    assert len(idx)==50
    raw=joint.native(source,'V',contract['counts']['V'])[idx]
    views={}
    for view in joint.VIEWS:
        rows=np.stack([joint.source_receive(view,(int(i),joint.SOURCE[int(r)],x))
                       for i,r,x in zip(idx,rx,raw,strict=True)])
        inp=joint.received_aperture(rows,device)
        parent_out=joint.recovered(parent,tracker,inp)
        power=inp[...,:384].square().mean(dim=(1,2,3)).clamp_min(1e-12)
        y, _, quality, rms=coordinates(tracker,inp[...,:384])
        edges=complex_iq(inp[...,384:])
        views[view]={}
        for arm,model in models.items():
            gain=model.gain(y,quality,rms,edges).expand_as(rms)
            assert ((gain >= .05-1e-7) & (gain <= .95+1e-7)).all()
            out=joint.recovered(model,tracker,inp)
            assert torch.equal(out[...,384:],inp[...,384:])
            relative=((out[...,:384]-parent_out[...,:384]).square().mean(dim=(1,2,3))/power).sqrt()
            q=[float(x) for x in torch.quantile(gain.flatten(),torch.tensor([.1,.5,.9],device=device)).tolist()]
            views[view][arm]=dict(chirp_gain_p10=q[0],chirp_gain_median=q[1],chirp_gain_p90=q[2],
                correction_RMS_median=float(relative.median()),fraction_above_half=float((gain>.5).float().mean()))
print(json.dumps(dict(n_packets=50,measurements=views,target_reads=0,source_truth_reads=0,
                      physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'))))
