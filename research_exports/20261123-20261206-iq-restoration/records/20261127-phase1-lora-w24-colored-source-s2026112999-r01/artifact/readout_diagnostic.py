"""Post-freeze readout diagnostic using V IQ without TX truth."""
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

assert name==joint.RUN_COLOR
device='cuda:0'
with torch.no_grad():
    contract, f0, g0, tracker=joint.boot(runtime,device)
    g1=joint.continuation_parent(runtime,contract,f0,g0,device,joint.RUN_STRONG)
    model={arm:joint.load_row(root,arm,contract,f0,g1,device)[0] for arm in joint.COLOR_ARMS}
    source=Path(runtime['source_root'])
    idx, rx, _=joint.panel(source,contract)
    select=np.concatenate([np.flatnonzero(rx==receiver)[:10] for receiver in np.unique(rx)])
    idx,rx=idx[select],rx[select]
    assert len(idx)==50
    raw=joint.native(source,'V',contract['counts']['V'])[idx]
    observed={}
    rng = np.random.default_rng(2026112787)
    noise = (rng.standard_normal(raw.shape) + 1j*rng.standard_normal(raw.shape)).astype(np.complex64)
    noise *= np.sqrt(np.mean(np.abs(raw)**2,axis=-1,keepdims=True) /
                     np.mean(np.abs(noise)**2,axis=-1,keepdims=True))
    white = joint.tensor(noise.view(np.float32),device).view(torch.complex64).unflatten(-1,(8,1024))
    noise_shape = joint.PassbandMatchedNoise(tracker,torch.Generator(device=device).manual_seed(2026112789))
    colored = noise_shape(white)
    p0,p1=(noise_shape.center_power(x.flatten(1)) for x in (white,colored))
    p_error = float(((p1-p0)/p0.clamp_min(1e-12)).abs().max().item())
    f = torch.fft.fftfreq(raw.shape[-1],d=1e-6,device=device).abs()
    def outer_fraction(x):
        p=torch.fft.fft(x.flatten(1)).abs().square()
        return (p[:,f>=300_000].sum(-1)/p.sum(-1)).median().item()
    calibration = dict(max_relative_center_power_error=p_error,
                       white_outer_fraction=outer_fraction(white),colored_outer_fraction=outer_fraction(colored))
    colored=np.array(colored.flatten(1).contiguous().view(torch.float32).cpu().tolist(),dtype=np.float32).view(np.complex64)
    snr_probes = {'source_awgn_-8':-8,'source_awgn_-4':-4,'source_awgn_0':0,'source_awgn_+4':4}
    snr_probes.update({v.replace('awgn','colored'):d for v,d in tuple(snr_probes.items())})
    for view in ('clean',joint.VIEWS[-1],*snr_probes):
        if view in snr_probes:
            base=colored if 'colored' in view else noise
            rows=(raw + 10**(-snr_probes[view]/20)*base).astype(np.complex64)
        else:
            rows=np.stack([joint.source_receive(view,(int(i),joint.SOURCE[int(r)],x))
                           for i,r,x in zip(idx,rx,raw,strict=True)])
        inp=joint.received_aperture(rows,device)
        prev=joint.recovered(g1,tracker,inp)
        denominator=inp[...,:384].square().mean(dim=(1,2,3)).clamp_min(1e-12)
        if view=='clean':
            clean=inp
        values={}
        for arm,net in {'G1':g1,**model}.items():
            result=joint.recovered(net,tracker,inp)
            assert torch.equal(result[...,384:],inp[...,384:])
            relative=(result[...,:384]-prev[...,:384]).square().mean(dim=(1,2,3))/denominator
            clean_error=(result[...,:384]-clean[...,:384]).square().mean(dim=(1,2,3))/denominator
            magnitude=relative.sqrt().cpu().numpy()
            values[arm]=dict(correction_rms_median=float(np.median(magnitude)),
                             correction_rms_p95=float(np.percentile(magnitude,95)),
                             center_NMSE_vs_normalized_clean_median=float(np.median(clean_error.cpu().numpy())))
        observed[view]=values
print(json.dumps(dict(n_packets=50,measurements=observed,calibration=calibration,target_reads=0,source_truth_reads=0,
                      physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'))))
