import json
import os
from pathlib import Path
import sys

release = Path('n607-project:/releases/20261128-phase1-lora-wisig-gain-dura-paired-detail-s2026113071-r01-release')
os.chdir(release)
sys.path.insert(0, str(release))
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import numpy as np
import torch
from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, tensor
from experiments.pamf_lora_main import gain_dura_screen as screen, gain_dura_stage_fit as fitted
from experiments.pamf_lora_main.w24_native_dura import capture_scale
from experiments.pamf_restoration.models import complex_iq, pair

def stage_input(y, scale):
    if dataset == 'lora':
        return y/scale, gain(y)/scale
    return y, gain(y)[-1]

def error(x, clean):
    residual = x/capture_scale(x)-clean/capture_scale(clean)
    return residual.abs().square().mean(-1)

numerical_policy()
dataset = sys.argv[1]
root = Path('n607-project:/runs/20261128-phase1-lora-wisig-gain-dura-paired-detail-s2026113071-r01')
rt = read(release/'runtime.json')
if read(root/'state.json')['status'] != 'ANALYZED':
    raise ValueError('Only post-freeze diagnostic allowed')
modes = screen.PAIRED_MODES
if read(root/dataset/'complete.json') != screen.panel_receipt(dataset,160,modes):
    raise ValueError('Expected scored source-only panel')
with np.load(root/dataset/'predictions.npz', allow_pickle=False) as frozen:
    panel = frozen['ids'][:24]
if dataset == 'lora':
    _, _, _, dura, gain = fitted.training_components(rt, dataset, 'cpu')
    joint = sys.modules['experiments.pamf_lora_main.w24_joint_pamf']
    source = Path(screen.lora_archives(rt)[0]['source_root'])
    contract = joint.source_contract(source)
    rows, ids = screen.lora_panel(rt, joint, source, contract)
    if not np.array_equal(panel,ids[:24]):
        raise ValueError('LoRa blind id mismatch')
    raw = joint.native(source,'V',contract['counts']['V'])[rows[:24]]
    jobs = [(int(i), joint.SOURCE[0], x) for i,x in zip(rows,raw,strict=False)]

    def iq(view):
        values = np.stack([joint.source_receive(view, x) for x in jobs])
        return tensor(values.view(np.float32), 'cpu').view(torch.complex64)
else:
    original, cfg = screen.wifi_context(rt)
    core = original.tri.core
    parent = Path(cfg['parent_root'])
    path = parent.parent/core.R69_RUN/'stage2'/core.KIND/'final.pt'
    dura, proof = core.load_checkpoint(path,'cpu')
    if (proof['arm'],proof['epoch'],proof['updates'],proof['code_commit']) != ('stage2',20,4940,core.R69_COMMIT):
        raise ValueError('Unexpected WiSig checkpoint')
    gain = screen.load_wifi_gain(rt,'cpu')
    cache, _, _, _, ids, rx, _ = core.handles(cfg)
    rows = screen.panel_rows(rt, dataset, ids, rx)[:24]
    if not np.array_equal(panel, np.asarray(ids)[rows]):
        raise ValueError('WiSig blind id mismatch')

    def iq(view):
        values = np.load(cache/'validation_full'/f'{view}.npy',mmap_mode='r',allow_pickle=False)[rows]
        return complex_iq(tensor(values,'cpu'))

stage = fitted.load_gates(rt,dataset,'cpu')
dura.eval().requires_grad_(False)

rng=torch.Generator().manual_seed(2026113172)
metrics={name:{'waveform':[], 'paired_detail':[]} for name in modes[3:]}
with torch.no_grad():
    for raw in iq('clean').split(4):
        scale = capture_scale(raw)
        observations=[]
        for _ in range(2):
            clean, distorted=fitted.source_training_pair(raw,rng)
            if dataset=='lora':
                prior=gain(distorted*scale)/scale
            else:
                clean, distorted=clean*scale, distorted*scale
                prior=gain(distorted)[-1]
            received=pair(distorted)
            observations.append((received,prior,dura.estimate_context(received),clean))
        for name, gate in zip(modes[3:],stage,strict=True):
            outputs=[gate(y,g,context,dura.prior) for y,g,context,_ in observations]
            waveform=.5*sum(fitted.phase_sensitive_loss(z,v[-1]) for z,v in zip(outputs,observations,strict=True))
            detail=fitted.paired_detail_loss(outputs[0][-1],outputs[1][-1],raw)
            metrics[name]['waveform'].append(float(waveform))
            metrics[name]['paired_detail'].append(float(detail))
result={name:{metric:float(np.mean(values)) for metric,values in metrics[name].items()} for name in metrics}
print(json.dumps(dict(dataset=dataset, source_V_n=24, seed=2026113172, target_reads=0, F_reads=0,
                      TX_reads=0, scope='Same twenty-four frozen source panel clean IQ, two new generic disturbances',
                      metrics=result), indent=2))
