"""Source-only ablation of native information outside the fixed W24 frontend."""

import importlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import splu


@torch.no_grad()
def source_ablation(rt, joint, native, device):
    from concurrent.futures import ThreadPoolExecutor
    from functools import partial

    root, source = Path(rt['run_root']), Path(rt['source_root'])
    receipt = json.loads((root/'full_native'/'source-predictions.json').read_bytes())
    assert receipt['status']=='PREDICTIONS_FROZEN' and not receipt['source_truth_reads'] and not receipt['target_reads']
    mode = native.RUNS[rt['run_id']][-1]
    f, g, tracker, contract = native.load_readers(joint,rt,device)
    projector = g[mode].projector
    indices, rx, ids = joint.panel(source,contract)
    assert receipt['physical_ids']==ids and receipt['views']==list(joint.VIEWS)
    archived = root/'full_native'/'predictions.npz'
    x = joint.native(source,'V',contract['counts']['V'])[indices]
    jobs = [(int(i),joint.SOURCE[int(r)],z) for i,r,z in zip(indices,rx,x,strict=True)]
    estimates, summary = {}, {}
    with np.load(archived,allow_pickle=False) as file, ThreadPoolExecutor(max_workers=4) as pool:
        for view in joint.VIEWS:
            stream = iter(pool.map(partial(joint.source_receive,view),jobs))
            predictions = []
            for offset in range(0,len(ids),32):
                full = np.stack([next(stream) for _ in range(min(32,len(ids)-offset))])
                raw_ap = joint.received_aperture(full,device)
                direct = joint.classify_aperture(f,raw_ap)
                a = native.render(joint,f,g,mode,full,device)
                def shift(_model,_input,output):
                    return output.unflatten(-1,(8,1024)).roll(512,dims=-1).flatten(-2)
                handle = projector.register_forward_hook(shift)
                try:
                    b = native.render(joint,f,g,mode,full,device)
                finally:
                    handle.remove()
                predictions.append(np.stack((direct,a,b)))
            a = np.concatenate(predictions,axis=1)
            assert np.array_equal(a[:2],file[view][[receipt['modes'].index('direct'),receipt['modes'].index(mode)]])
            estimates[view] = a.tolist()
            summary[view] = {'cue_shift_native_samples':512}
    return dict(status='PREDICTIONS_FROZEN',n_packets=len(ids),variants=['direct',mode+'_aligned_cue',mode+'_half_chirp_shifted_cue'],
                physical_ids=ids,predictions=estimates,view_input_stats=summary,source_truth_reads=0,target_reads=0)


if __name__ == '__main__':
    project = Path.cwd()
    name = sys.argv[1]
    release = project/'releases'/f'{name}-release'
    rt = json.loads((release/'runtime.json').read_bytes())
    reference = Path(rt['w24_release_root'])
    os.chdir(reference)
    sys.path.insert(0,str(reference))
    package = importlib.import_module('experiments.pamf_lora_main')
    package.__path__.append(str(release/'experiments/pamf_lora_main'))
    from experiments.pamf_lora_main import w24_joint_pamf as joint

    from experiments.pamf_lora_main import w24_native_training as native
    print(json.dumps(source_ablation(rt,joint,native,'cuda:0')))
