"""Train class-balanced source-listwise routing over direct, realgain and DURA fusion."""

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
from experiments.pamf_lora_main.dura_real_gain_spectral_route import SpectralRouteGate, spectral_route_features
from experiments.pamf_lora_main.dura_real_gain_packet2d import PacketR17Gain
from experiments.pamf_lora_main.dura_real_gain_r17_fit import boot
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_lora_main.dura_real_gain_unroll import fused_anchor_unroll

RUN='20261128-phase1-lora-spectral-route-s2026114177-r01'
PARENT='20261128-phase1-lora-r07-hard-margin-s2026113337-r01'
SCALE_PARENT='20261128-phase1-lora-scale-guided-s2026113905-r01'
SEED,STEPS,BATCH=2026114177,1500,128


def source_pairs(joint,source,contract,root,parent_root):
    from concurrent.futures import ThreadPoolExecutor
    from leo_practical.channel import normalize_input
    from experiments.pamf_lora_main.w24_native_full import native_full_view
    rng=np.random.default_rng(SEED+4);labels=joint.training_labels(source,contract)
    with np.load(parent_root/'train-source-ids.npz',allow_pickle=False) as a:excluded=a['ids'].copy()
    with np.load(parent_root.parent/SCALE_PARENT/'train-source-ids.npz',allow_pickle=False) as a:
        excluded=np.unique(np.concatenate((excluded,a['ids'])))
    records=[]
    for role,count in (('L_s',20),('U_s',900)):
        packets,receivers,ids,_=joint.source_role(source,contract,role)
        eligible=~np.isin(ids,excluded)
        selected=np.sort(np.concatenate([rng.choice(np.flatnonzero((receivers==rx)&eligible),count,replace=False)
                                         for rx in joint.SOURCE]))
        records.append((np.asarray(packets[selected]),receivers[selected],ids[selected],selected))
    clean_raw=np.concatenate((records[0][0],records[1][0]))
    receivers=np.concatenate((records[0][1],records[1][1]));ids=np.concatenate((records[0][2],records[1][2]))
    if len(np.unique(ids))!=len(ids) or np.isin(ids,excluded).any():
        raise ValueError('Gate source packets must exclude direct parent training IDs')
    clean=np.stack([normalize_input(x)[0] for x in clean_raw]).astype(np.complex64)
    def generate(i):
        return native_full_view(clean_raw[i],'practical_low_urban',str(receivers[i]),str(ids[i]),
                                'lora-spectral-route-source-2026114177')
    with ThreadPoolExecutor(max_workers=4) as pool:
        values=[]
        for i,value in enumerate(pool.map(generate,range(len(clean_raw))),1):
            values.append(value)
            if i%128==0:print('LORA_GATE_SOURCE_GENERATE',i,len(clean_raw),flush=True)
    with (root/'train-source-ids.npz').open('xb') as stream:
        np.savez(stream,ids=ids,receivers=receivers,L_count=100,U_count=4500)
    return clean,np.stack(values),np.asarray(labels)[records[0][3]]


def fit(rt):
    joint,native,old,contract,reader,tracker,baseline,r17=boot(rt)
    project=Path(rt['project']);root=Path(rt['run_root']);parent_root=project/'runs'/PARENT
    ckpt=torch.load(parent_root/'gain.pt',map_location=DEVICE,weights_only=True);proof=read(parent_root/'fit.json')
    if (ckpt['proof']!=proof or (proof['status'],proof['seed'],proof['updates'])!=('SOURCE_FROZEN',2026113337,1500)
            or not proof['F_frozen'] or any(proof[k] for k in ('U_truth_reads','V_reads','target_reads'))):
        raise ValueError('Expected fixed same-contract source-only LoRa parent')
    r17.estimator.load_state_dict(ckpt['estimator'],strict=True);r17.eval().requires_grad_(False)
    parent_gain=PacketR17Gain(1024).to(DEVICE).eval().requires_grad_(False)
    parent_gain.load_state_dict(ckpt['weights'],strict=True)
    prep_start=monotonic();clean,observed,labels=source_pairs(joint,Path(old['source_root']),contract,root,parent_root)
    prep_seconds=monotonic()-prep_start
    def logits(z):
        raw=np.asarray(z.contiguous().view(torch.float32).tolist(),dtype=np.float32).view(np.complex64)
        value=reader(joint.received_aperture(raw,DEVICE))[0]
        if value.ndim!=2 or len(value)!=len(z) or not torch.isfinite(value).all():
            raise ValueError('Expected finite frozen default-head logits')
        return value
    feats=[];preferences=[];classes=[];active_count=0;started=monotonic()
    with torch.no_grad():
        for start in range(0,len(clean),8):
            stop=min(start+8,len(clean));clean_raw=as_complex(clean[start:stop])
            clean_logits=logits(clean_raw);confidence,pseudo=clean_logits.softmax(-1).max(-1)
            source_labels=pseudo.clone();active=confidence>=.95
            if start<100:
                count=min(stop,100)-start
                source_labels[:count]=torch.as_tensor(labels[start:start+count],device=DEVICE,dtype=torch.long)
                active[:count]=True
            active_count+=int(active.sum())
            for raw in (clean_raw,as_complex(observed[start:stop])):
                scale=packet_scale(raw);n=raw/scale;prior,_=baseline(n);base=baseline(raw)[0]
                parent=fused_anchor_unroll(r17,parent_gain,n,prior)*scale
                direct_logits=logits(raw);base_logits=logits(base);parent_logits=logits(parent)
                outputs=(direct_logits,base_logits,parent_logits)
                losses=torch.stack([F.cross_entropy(value,source_labels,reduction='none') for value in outputs],dim=-1)
                preference=torch.softmax(-losses / .5,dim=-1)
                feats.append(spectral_route_features(outputs,(raw,base,parent))[active].cpu())
                preferences.append(preference[active].cpu());classes.append(source_labels[active].cpu())
            if stop%128==0:print('LORA_CLEAN_GATE_SOURCE_FEATURES',stop,len(clean),flush=True)
    features=torch.cat(feats).to(DEVICE);target=torch.cat(preferences).to(DEVICE);labels_by_view=torch.cat(classes).numpy()
    if len(target)<128 or not torch.isfinite(target).all():
        raise ValueError('Insufficient finite active source examples for listwise risk learning')
    class_pools=[np.flatnonzero(labels_by_view==k) for k in range(10)]
    if any(len(pool)==0 for pool in class_pools):raise ValueError('All ten lawful source pseudo/true label groups must be represented')
    torch.manual_seed(SEED);rng=np.random.default_rng(SEED);gate=SpectralRouteGate().to(DEVICE).train()
    optimizer=torch.optim.AdamW(gate.parameters(),lr=1e-3,weight_decay=1e-4)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=1e-5)
    for step in range(1,STEPS+1):
        chosen=np.concatenate([rng.choice(pool, BATCH//10, replace=True) for pool in class_pools])
        extra=rng.choice(10,BATCH-len(chosen),replace=False)
        chosen=np.concatenate((chosen,[rng.choice(class_pools[k]) for k in extra]))
        index=torch.as_tensor(chosen,device=DEVICE,dtype=torch.long)
        loss=-(target[index]*F.log_softmax(gate(features[index]),dim=-1)).sum(-1).mean()
        optimizer.zero_grad(set_to_none=True);loss.backward()
        if step==1 and (not torch.isfinite(gate.net[-1].weight.grad).all() or not bool(gate.net[-1].weight.grad.norm()>0)):
            raise ValueError('Gate must receive finite nonzero source gradient')
        norm=torch.nn.utils.clip_grad_norm_(gate.parameters(),1.,error_if_nonfinite=True)
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite source gate loss')
        optimizer.step();schedule.step()
        if step==1 or step%100==0:print('LORA_TRIO_GATE_FIT',step,float(loss.detach()),float(norm),flush=True)
    torch.cuda.synchronize()
    result=dict(status='SOURCE_FROZEN',dataset='lora',seed=SEED,updates=STEPS,parent=PARENT,F_frozen=True,
        U_truth_reads=0,V_reads=0,target_reads=0,source_L_pool=100,source_U_pool=4500,pseudo_threshold=.95,
        active_source_count=active_count,listwise_count=len(target),choice_counts=[int((target.argmax(-1)==k).sum()) for k in range(3)], listwise_temperature=.5, class_counts=[len(x) for x in class_pools], class_balanced_batches=True,
        source_parent_ids_excluded=True,source_views_per_packet=2,excluded_scale_parent_ids=SCALE_PARENT,source_channel='clean and full practical_low_urban',channel_preparation_seconds=prep_seconds,
        feature_and_fit_seconds=monotonic()-started,params=sum(p.numel() for p in gate.parameters()),
        peak_cuda_bytes=torch.cuda.max_memory_allocated())
    with (root/'gate.pt').open('xb') as stream:torch.save(dict(weights=gate.state_dict(),proof=result),stream)
    write(root/'fit.json',result)


def dispatch(runtime):
    rt=read(runtime);root=Path(rt['run_root']);root.mkdir(exist_ok=False)
    try:
        lines=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True).splitlines()
        available=[g for g,free in (tuple(int(x.strip()) for x in line.split(',')) for line in lines) if free>=12288]
        gpu=next(x for x in (5,0,6,2,3,1,4,7) if x in available)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
        with (root/'fit.log').open('x',encoding='utf-8') as log:
            proc=subprocess.Popen([sys.executable,'-u','-m',__spec__.name,'fit',str(runtime)],env=env,
                                  stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        write(root/'state.json',dict(status='FIT',pid=proc.pid,gpu=gpu),exclusive=False)
        if proc.wait():raise RuntimeError('Source gate fit failed; preserve partial outputs')
        write(root/'state.json',dict(status='SOURCE_FROZEN',gpu=gpu),exclusive=False)
    except Exception as error:
        write(root/'state.json',dict(status='FAILED',error=str(error)),exclusive=False);raise


def publish(repo,output,context,ssh_config):
    from experiments.pamf_lora_main.publish import release,release_commit
    source=read(context);rt={k:source[k] for k in ('project','python','frozen_sources')}
    project=PurePosixPath(rt['project']);runs,releases=project/'runs',project/'releases'
    rt.update(run_id=RUN,runner=__spec__.name,code_commit=release_commit(repo),
        release_root=str(releases/f'{RUN}-release'),run_root=str(runs/RUN),
        external_releases=[str(runs/x) for x in (PARENT,SCALE_PARENT,LORA_ACTION,LORA_GAIN)]+[str(releases/f'{LORA_GAIN}-release')])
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
