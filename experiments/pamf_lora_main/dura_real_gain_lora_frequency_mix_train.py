"""Train a source-supervised real-frequency mix of LoRa physical restorers."""

import argparse
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, LORA_ACTION, LORA_GAIN, as_complex
from experiments.pamf_lora_main.dura_real_gain_frequency_mix import FrequencyMix
from experiments.pamf_lora_main.dura_real_gain_no_harm import no_harm_loss
from experiments.pamf_lora_main.dura_real_gain_packet2d import PacketR17Gain
from experiments.pamf_lora_main.dura_real_gain_r17_fit import boot
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_lora_main.dura_real_gain_unroll import fused_anchor_unroll

RUN = '20261128-phase1-lora-frequency-mix-s2026113481-r01'
PARENT = '20261128-phase1-lora-r07-hard-margin-s2026113337-r01'
SEED, STEPS, ROLE_BATCH = 2026113481, 1500, 5


def source_pairs(joint, source, contract, root):
    from concurrent.futures import ThreadPoolExecutor
    from leo_practical.channel import normalize_input
    from experiments.pamf_lora_main.w24_native_full import native_full_view
    rng = np.random.default_rng(SEED+4)
    labels = joint.training_labels(source, contract)
    records = []
    for role, count in (('L_s',500), ('U_s',1000)):
        packets, receivers, ids, _ = joint.source_role(source, contract, role)
        selected = np.sort(np.concatenate([rng.choice(np.flatnonzero(receivers == rx),count,replace=False)
                                           for rx in joint.SOURCE]))
        records.append((np.asarray(packets[selected]),receivers[selected],ids[selected],selected))
    clean_raw = np.concatenate((records[0][0],records[1][0]))
    receivers = np.concatenate((records[0][1],records[1][1]))
    ids = np.concatenate((records[0][2],records[1][2]))
    if len(np.unique(ids)) != len(ids):
        raise ValueError('Source L/U physical packets must be distinct')
    clean = np.stack([normalize_input(x)[0] for x in clean_raw]).astype(np.complex64)
    def generate(i):
        return native_full_view(clean_raw[i],'practical_low_urban',str(receivers[i]),str(ids[i]),
                                'lora-frequency-mix-source-2026113481')
    with ThreadPoolExecutor(max_workers=4) as pool:
        observed=[]
        for i,value in enumerate(pool.map(generate,range(len(clean_raw))),1):
            observed.append(value)
            if i % 128 == 0:
                print('LORA_FREQUENCY_SOURCE_GENERATE',i,len(clean_raw),flush=True)
    with (root/'train-source-ids.npz').open('xb') as stream:
        np.savez(stream,ids=ids,receivers=receivers,L_count=2500,U_count=5000)
    return clean,np.stack(observed),np.asarray(labels)[records[0][3]],receivers


def fit(rt):
    joint,native,old,contract,reader,tracker,baseline,r17=boot(rt)
    project=Path(rt['project']);root=Path(rt['run_root'])
    parent_root=project/'runs'/PARENT
    ckpt=torch.load(parent_root/'gain.pt',map_location=DEVICE,weights_only=True)
    proof=read(parent_root/'fit.json')
    if (ckpt['proof'] != proof or (proof['status'],proof['seed'],proof['updates']) !=
            ('SOURCE_FROZEN',2026113337,1500) or not proof['F_frozen'] or
            any(proof[k] for k in ('U_truth_reads','V_reads','target_reads'))):
        raise ValueError('Expected fixed same-contract source-only LoRa parent')
    r17.estimator.load_state_dict(ckpt['estimator'],strict=True)
    r17.eval().requires_grad_(False)
    parent_gain=PacketR17Gain(1024).to(DEVICE).eval().requires_grad_(False)
    parent_gain.load_state_dict(ckpt['weights'],strict=True)
    prep_started=monotonic()
    clean_source,observed_source,labels,receivers=source_pairs(joint,Path(old['source_root']),contract,root)
    prep_seconds=monotonic()-prep_started
    torch.manual_seed(SEED);rng=np.random.default_rng(SEED)
    mix=FrequencyMix().to(DEVICE).train()
    optimizer=torch.optim.AdamW(mix.parameters(),lr=1e-4,weight_decay=1e-4)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=1e-6)
    accepted=0;started=monotonic()
    for step in range(1,STEPS+1):
        li=np.asarray([rng.choice(np.flatnonzero(receivers[:2500]==rx)) for rx in joint.SOURCE])
        ui=np.asarray([rng.choice(np.flatnonzero(receivers[2500:]==rx)) for rx in joint.SOURCE])
        indices=np.concatenate((li,2500+ui))
        raw=as_complex(observed_source[indices]);scale=packet_scale(raw)
        observed=raw/scale;clean=as_complex(clean_source[indices])/scale
        with torch.no_grad():
            p,_=baseline(observed);pc,_=baseline(clean)
            branch=fused_anchor_unroll(r17,parent_gain,observed,p)
            branch_clean=fused_anchor_unroll(r17,parent_gain,clean,pc)
            ap,_=joint.normalize_aperture(tracker.aperture(clean))
            confidence,pseudo=reader(ap)[0][ROLE_BATCH:].softmax(-1).max(-1)
            ap,_=joint.normalize_aperture(tracker.aperture(p))
            base_logits=reader(ap)[0]
        output,weight=mix(observed,branch,p)
        preserved,_=mix(clean,branch_clean,pc)
        ap,_=joint.normalize_aperture(tracker.aperture(output));logits=reader(ap)[0]
        targets=torch.cat((torch.as_tensor(labels[li],device=DEVICE,dtype=torch.long),pseudo))
        active=torch.cat((torch.ones(ROLE_BATCH,device=DEVICE,dtype=torch.bool),confidence>=.95))
        ce=F.cross_entropy(logits,targets,reduction='none')
        recognition=(ce*active).sum()/active.sum().clamp_min(1)
        protection=no_harm_loss(logits,base_logits,targets,active)
        wave=(output-clean).abs().square().mean()
        keep=(preserved-pc).abs().square().mean()
        smooth=(weight[:,1:]-weight[:,:-1]).square().mean()
        loss=recognition+2.*protection+.1*wave+1.5*keep+.01*smooth
        optimizer.zero_grad(set_to_none=True);loss.backward()
        if step==1:
            grad=mix.net[-1].weight.grad
            if not torch.isfinite(grad).all() or not bool(grad.norm()>0):
                raise ValueError('Frequency mixture must receive finite nonzero gradient')
            if any(p.grad is not None for p in reader.parameters()) or any(p.grad is not None for p in r17.parameters()):
                raise ValueError('Reader and physical parent must stay frozen')
        norm=torch.nn.utils.clip_grad_norm_(mix.parameters(),1.,error_if_nonfinite=True)
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite source loss')
        optimizer.step();schedule.step();accepted+=int((confidence>=.95).sum())
        if step==1 or step%50==0:print('LORA_FREQUENCY_MIX_FIT',step,float(loss.detach()),float(norm),flush=True)
    torch.cuda.synchronize()
    result=dict(status='SOURCE_FROZEN',dataset='lora',seed=SEED,updates=STEPS,
        labeled_exposures=STEPS*ROLE_BATCH,unlabeled_exposures=STEPS*ROLE_BATCH,
        accepted_pseudolabels=accepted,pseudo_threshold=.95,F_frozen=True,U_truth_reads=0,V_reads=0,target_reads=0,
        source_L_pool=2500,source_U_pool=5000,parent=PARENT,physical_restorers='fixed realgain and s3337 fusion',
        channel_preparation_seconds=prep_seconds,channel='full practical_low_urban',R02_trainable=False,
        R07_trainable=False,R17_priors_trainable=False,params=sum(p.numel() for p in mix.parameters()),
        seconds=monotonic()-started,peak_cuda_bytes=torch.cuda.max_memory_allocated())
    with (root/'gain.pt').open('xb') as stream:torch.save(dict(weights=mix.state_dict(),proof=result),stream)
    write(root/'fit.json',result)


def dispatch(runtime):
    rt=read(runtime);root=Path(rt['run_root']);root.mkdir(exist_ok=False)
    try:
        lines=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free',
                                       '--format=csv,noheader,nounits'],text=True).splitlines()
        available=[gpu for gpu,free in (tuple(int(x.strip()) for x in line.split(',')) for line in lines) if free>=12288]
        gpu=next(x for x in (0,6,2,3,1,4,7,5) if x in available)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
        with (root/'fit.log').open('x',encoding='utf-8') as log:
            proc=subprocess.Popen([sys.executable,'-u','-m',__spec__.name,'fit',str(runtime)],env=env,
                                  stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        write(root/'state.json',dict(status='FIT',pid=proc.pid,gpu=gpu),exclusive=False)
        if proc.wait():raise RuntimeError('Source fit failed; preserve partial outputs')
        write(root/'state.json',dict(status='SOURCE_FROZEN',gpu=gpu),exclusive=False)
    except Exception as error:
        write(root/'state.json',dict(status='FAILED',error=str(error)),exclusive=False);raise


def publish(repo,output,context,ssh_config):
    from experiments.pamf_lora_main.publish import release,release_commit
    source=read(context);rt={k:source[k] for k in ('project','python','frozen_sources')}
    project=PurePosixPath(rt['project']);runs,releases=project/'runs',project/'releases'
    rt.update(run_id=RUN,runner=__spec__.name,code_commit=release_commit(repo),
        release_root=str(releases/f'{RUN}-release'),run_root=str(runs/RUN),
        external_releases=[str(runs/x) for x in (PARENT,LORA_ACTION,LORA_GAIN)]+[str(releases/f'{LORA_GAIN}-release')])
    release(repo,output,rt,ssh_config)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);commands=parser.add_subparsers(dest='action',required=True)
    for action in ('dispatch','fit'):commands.add_parser(action).add_argument('runtime',type=Path)
    pub=commands.add_parser('publish')
    for field in ('repo','output','context','ssh-config'):pub.add_argument('--'+field,type=Path,required=True)
    args=vars(parser.parse_args());action=args.pop('action')
    if action=='publish':publish(**args)
    elif action=='dispatch':dispatch(args['runtime'])
    else:fit(read(args['runtime']))
