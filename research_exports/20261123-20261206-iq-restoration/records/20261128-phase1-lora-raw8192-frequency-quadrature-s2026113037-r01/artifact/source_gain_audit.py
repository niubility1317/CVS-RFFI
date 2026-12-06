"""Measure source-only frozen edit geometry using isolated additive-noise reference."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
import importlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

project = Path.cwd()
run = sys.argv[1]
release = project/'releases'/f'{run}-release'
rt = json.loads((release/'runtime.json').read_bytes())
source_panel = Path(rt['run_root'])/'full_native'/'source-predictions.json'
receipt = json.loads(source_panel.read_bytes())
if receipt['status'] != 'PREDICTIONS_FROZEN' or receipt['target_reads'] or receipt['source_truth_reads']:
    raise ValueError('Require source-only freeze')
w24 = Path(rt['w24_release_root'])
os.chdir(w24)
sys.path.insert(0,str(w24))
package = importlib.import_module('experiments.pamf_lora_main')
package.__path__.append(str(release/'experiments/pamf_lora_main'))
from experiments.pamf_lora_main import w24_joint_pamf as joint
from experiments.pamf_lora_main import w24_native_training as native
from experiments.pamf_lora_main.w24_edit_budget_audit import full_components


def summary(x):
    return np.quantile(x,[.1,.5,.9],axis=0).tolist()


def geometry(edit,desired):
    edit,desired = [x.flatten(1) for x in (edit,desired)]
    incidence = (edit * desired.conj()).sum(-1).real
    observed = torch.linalg.vector_norm(edit,dim=-1).clamp_min(1e-9)
    reference = torch.linalg.vector_norm(desired,dim=-1).clamp_min(1e-9)
    along = incidence/reference
    side = (observed.square()-along.square()).clamp_min(0).sqrt()
    remaining = torch.linalg.vector_norm(desired-edit,dim=-1)/reference
    return torch.stack((incidence/(reference*observed),along/reference,side/reference,remaining),dim=-1)


@torch.no_grad()
def run_audit():
    device='cuda:0'
    _, models, tracker, contract = native.load_readers(joint,rt,device)
    source=Path(rt['source_root'])
    rows, rx, identifiers = joint.panel(source,contract)
    if identifiers != receipt['physical_ids']:
        raise ValueError('Source order differs from the registered reference')
    clean=joint.native(source,'V',contract['counts']['V'])[rows]
    jobs=[(int(row),joint.SOURCE[int(i)],packet) for row,i,packet in zip(rows,rx,clean,strict=True)]
    report={}
    spectral = {}
    def retain_logits(module, _args, result):
        spectral['logits'] = result.detach()
    def measure_gains(module, args, _result):
        y, state = args
        entries = spectral.pop('logits').unflatten(0,y.shape[:2])
        denom = (1. + entries.square().sum(-2)).sqrt()
        real = .5*entries[...,0,:]/denom
        imag = .5*entries[...,1,:]/denom if module.quadrature else torch.zeros_like(real)
        weight = (torch.fft.fft(y-state,norm='ortho').abs().square() * module.edit_band)
        total = weight.sum((1,2)).clamp_min(1e-12)
        spectral['measure'] = torch.stack((
            (weight*real).sum((1,2))/total,
            (weight*(real < -.49)).sum((1,2))/total,
            ((weight*imag.square()).sum((1,2))/total).sqrt(),
        ),dim=-1).cpu().numpy()
    for model in models.values():
        model.core.innovation.gain.register_forward_hook(retain_logits)
        model.core.innovation.register_forward_hook(measure_gains)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for view in ('practical_low_suburban','practical_low_urban'):
            observed,signal=(np.stack(z) for z in zip(*pool.map(partial(full_components,view),jobs),strict=True))
            metrics={name:{'coarse':[],'final':[],'update_dose':[],'coarse_scaling_error':[],'gain_stats':[]} for name in models}
            for start in range(0,len(rows),8):
                x=observed[start:start+8]
                y=signal[start:start+8]
                obs,ideal=[joint.tensor(p.view(np.float32),device).view(torch.complex64) for p in (x,y)]
                center=tracker.aperture(obs)[..., :384]
                needed=tracker.aperture(ideal)[..., :384]-center
                for name,model in models.items():
                    coarse=tracker.aperture(model(obs,coarse_only=True))[..., :384]-center
                    final=tracker.aperture(model(obs))[..., :384]-center
                    for label,edit in (('coarse',coarse),('final',final)):
                        metrics[name][label].append(geometry(edit,needed).cpu().numpy())
                    ratio=(torch.linalg.vector_norm((final-coarse).flatten(1),dim=-1)/
                           torch.linalg.vector_norm(needed.flatten(1),dim=-1).clamp_min(1e-9))
                    metrics[name]['update_dose'].append(ratio.cpu().numpy())
                    deviation=torch.linalg.vector_norm((final-1.5*coarse).flatten(1),dim=-1)
                    metrics[name]['coarse_scaling_error'].append(
                        (deviation/torch.linalg.vector_norm(final.flatten(1),dim=-1).clamp_min(1e-9)).cpu().numpy())
                    metrics[name]['gain_stats'].append(spectral.pop('measure'))
            report[view]={name:{k:summary(np.concatenate(v)) for k,v in rows.items()}
                          for name,rows in metrics.items()}
    return dict(target_reads=0, source_truth_reads=0, physical=len(rows), quantiles=[.1,.5,.9], device=os.environ['CUDA_VISIBLE_DEVICES'],
                source_noise_trace_used_for_diagnostic_only=True,
                metrics=['cosine','signed_parallel_over_noise','orthogonal_over_noise','remaining_over_noise'],
                gain_metrics=['innovation_power_weighted_inphase_gain','innovation_power_at_minus_half','innovation_power_weighted_quadrature_rms'],
                views=report)


print(json.dumps(run_audit(),allow_nan=False))
