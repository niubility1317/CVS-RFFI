import json
from pathlib import Path
import numpy as np
from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main.full_packet_views import source_contract, source_role
from experiments.pamf_lora_main.channel_blind_source import partition
from experiments.pamf_lora_main.data import SOURCE, VIEWS

project=Path.cwd().parent.parent
cache=project/'runs/20261127-phase1-lora-w24-native-practical-supervision-s2026112991-r01/source_practical'
proof=read(cache/'complete.json')
assert proof['status']=='SOURCE_TRACE_FROZEN' and proof['data_role']=='U_s'
assert all(proof[k]==0 for k in ('F_reads','TX_reads','V_reads','target_reads'))
source=Path(proof['source_root'])
raw,rx,ids,_=source_role(source,source_contract(source),'U_s')
_,_,held=partition(rx,fit=4000)
assert len(held)==500 and len(np.unique(ids[held]))==500
pairs=np.load(cache/'pairs.npy',mmap_mode='r',allow_pickle=False)
assert pairs.shape==(len(raw),2,8192) and pairs.dtype==np.complex64
scene=np.empty(len(raw),dtype=np.uint8)
rng=np.random.default_rng(proof['seed'])
for receiver in SOURCE:
    chosen=np.flatnonzero(rx==receiver)
    scene[chosen]=rng.permutation(np.arange(len(chosen))%6)
assert np.bincount(scene,minlength=6).tolist()==[proof['scenes'][name] for name in VIEWS[1:]]

import torch
from experiments.cric_dura_comparison.io import tensor
from experiments.pamf_lora_main.runner import activate
from experiments.pamf_lora_main.w24_wide_transfer import training_runtime, load_restorer
from experiments.pamf_lora_main.w24_aperture_noise_audit import native_aperture, CENTER
from experiments.pamf_lora_main.w24_third_prior import (
    NATIVE_CENTER_ARMS, NATIVE_CENTER_RUN, PRACTICAL_ARMS, PRACTICAL_RUN, load_candidate,
)

torch.set_num_threads(2)
run=project/'runs'
rel=project/'releases'
context=read(rel/'20261127-phase1-lora-w24-formal-practical-cpu-s2026092702-r01-release/runtime.json')
from experiments import pamf_lora_main
pamf_lora_main.__path__.append(str(Path(context['w24_release_root'])/'experiments/pamf_lora_main'))
context['run_root']=str(run/PRACTICAL_RUN)
assert context['source_root']==str(source)
activate(context)
contract=source_contract(source)
load_restorer(*training_runtime(context),contract,'cpu')
fixed=[(NATIVE_CENTER_ARMS[1],run/NATIVE_CENTER_RUN),*((arm,run/PRACTICAL_RUN) for arm in PRACTICAL_ARMS)]
names=[k for k,_ in fixed]
arms=[load_candidate(root,contract,'cpu',arm)[0] for arm,root in fixed]
batches=[]
with torch.no_grad():
    for i in range(0,len(held),16):
        values=np.asarray(pairs[held[i:i+16]],dtype=np.complex64)
        received=tensor(np.ascontiguousarray(values[:,0]).view(np.float32),'cpu').view(torch.complex64)
        corrected=[np.from_dlpack(torch.lerp(received,m.restore_native(received),.5).cpu().contiguous()) for m in arms]
        batches.append(np.stack([native_aperture(z) for z in (values[:,0],values[:,1],*corrected)],axis=1))
        if (i//16)%8==0:
            print('FROZEN_G_U_SOURCE_ONLY',min(i+16,len(held)),flush=True)
wave=np.concatenate(batches,axis=0)
assert wave.shape==(500,2+len(arms),8,432) and np.isfinite(wave).all()

def power(a):
    return np.sum(np.abs(a)**2,axis=(1,2))

report={}
for i,key in enumerate(VIEWS[1:]):
    rows=wave[scene[held]==i]
    r={}
    for region,select in (('center',slice(None,CENTER)),('edges',slice(CENTER,None))):
        y,noiseless=(rows[:,j,:,select] for j in (0,1))
        e=noiseless-y
        p=np.maximum(power(e),1e-15)
        base={}
        for j,name in enumerate(names,2):
            z=rows[:,j,:,select]
            edit=z-y
            dose=np.sqrt(power(edit)/p)
            cos=np.clip(np.real(np.sum(edit*e.conj(),axis=(1,2)))/np.maximum(np.sqrt(power(edit)*p),1e-15),-1,1)
            energy=power(z-noiseless)/p
            fixed_dose=1-np.maximum(cos,0)**2
            fixed_direction=(1-dose)**2
            base[name]=dict(zip(
                ('edit_to_noise_norm','direction_cosine','actual_residual_to_noise_power','fix_dose_residual','fix_direction_residual'),
                [float(np.median(n)) for n in (dose,cos,energy,fixed_dose,fixed_direction)],strict=True))
        r[region]=base
    report[key]=dict(n=len(rows),**r)
print('EDITS '+json.dumps(report,sort_keys=True),flush=True)

