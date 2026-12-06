import json
import os
from pathlib import Path
import sys

release = Path('n607-project:/releases/20261128-phase1-lora-wisig-dura-spectral-guard-s2026113103-r01-release')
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
root = Path('n607-project:/runs/20261128-phase1-lora-wisig-dura-spectral-guard-s2026113103-r01')
rt = read(release/'runtime.json')
if read(root/'state.json')['status'] != 'ANALYZED':
    raise ValueError('Only post-freeze diagnostic allowed')
modes = screen.SPECTRAL_MODES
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

stage = fitted.load_gates(dict(rt,run_root=rt['spectral_from']),dataset,'cpu')[0]
dura.eval().requires_grad_(False)


from experiments.pamf_lora_main.gain_dura_variance import load_curve, variance_weight, project_reference_increment, protect_weak_spectrum
curve=load_curve(dict(rt,run_root=rt['train_bound_from']),dataset)

storage={name:{'weak_relative_rms':[],'strong_relative_rms':[],'weak_edit_energy_share':[]} for name in modes[3:]}
with torch.no_grad():
    for raw in iq('practical_low_urban').split(4):
        scale=capture_scale(raw) if dataset=='lora' else 1.
        received,real_gain=stage_input(raw,scale)
        incoming=pair(received)
        context=dura.estimate_context(incoming)
        anchor=real_gain if dataset=='lora' else complex_iq(dura.stage_outputs(incoming,context)[0][-1])
        weight=variance_weight(received,context[2],curve)
        effective=received+weight[:,None]*(anchor-received)
        spectrum=torch.fft.fft(effective.unflatten(-1,(8,-1)),norm='ortho').flatten(1)
        power=spectrum.abs().square()
        weak=power <= power.median(-1,keepdim=True).values
        shared=stage(incoming,real_gain,context,dura.prior,reference=anchor)[-1]
        for name,proposed in zip(modes[3:],(protect_weak_spectrum(anchor,shared),shared),strict=True):
            output=project_reference_increment(received,anchor,proposed,context[2],curve)
            delta=torch.fft.fft((output-effective).unflatten(-1,(8,-1)),norm='ortho').flatten(1)
            edit=delta.abs().square()
            for label,mask in (('weak_relative_rms',weak),('strong_relative_rms',~weak)):
                e=(edit*mask).sum(-1)
                p=(power*mask).sum(-1).clamp_min(1e-12)
                storage[name][label].extend((e/p).sqrt().tolist())
            storage[name]['weak_edit_energy_share'].extend(((edit*weak).sum(-1)/edit.sum(-1).clamp_min(1e-12)).tolist())
out={name:{key:float(np.median(values)) for key,values in row.items()} for name,row in storage.items()}
print(json.dumps(dict(dataset=dataset,source_V_n=24,source_truth_reads=0,F_reads=0,target_reads=0,
                      scope='Frozen source low-urban first 24 physical IDs; per-packet lower-half FFT-bin power split',
                      medians=out),indent=2))
