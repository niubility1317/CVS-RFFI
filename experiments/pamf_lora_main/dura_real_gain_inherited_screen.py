"""Fixed, truth-blind one-receiver test for source-initialized fusion."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import importlib
import multiprocessing
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, LORA_ACTION, LORA_GAIN, WISIG_PARENT, as_complex
from experiments.pamf_lora_main.dura_real_gain_inherited_source import RUNS as TRAIN, SEEDS
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale

RUNS={'lora':'20261130-phase1-lora-inherited-screen-s2026115073-r01',
      'wisig':'20261130-phase1-wisig-inherited-screen-s2026115081-r01'}
RX={'lora':'b200_2','wisig':'1-1'}
SELECTION_SEEDS={'lora':2026115073,'wisig':2026115081}
GPUS={'lora':5,'wisig':3}
COUNT=1000
VIEWS=('clean','practical_low_urban')
WISIG_PANELS=(
 '20261128-phase1-wisig-domain-robust-target-s2026114561-r01',
 '20261128-phase1-wisig-dura-anchor-target-s2026113209-r01',
 '20261128-phase1-wisig-dura-r07-fourstep-target-s2026113289-r01',
 '20261128-phase1-wisig-dura-r07-solve-target-s2026113281-r01',
 '20261128-phase1-wisig-pair-consistency-target-s2026113305-r01',
 '20261128-phase1-wisig-physical-distill-target-s2026113177-r01',
 '20261128-phase1-wisig-physical-gate-target-s2026113241-r01',
 '20261128-phase1-wisig-residual-contrast-target-s2026113265-r01')
REFERENCE='20261019-phase1-restoration-formal-frozen-residual-s2026092701-r05/reference'


def select(rt):
    dataset=rt['dataset']; root=Path(rt['run_root']); project=Path(rt['project'])
    rng=np.random.default_rng(SELECTION_SEEDS[dataset])
    if dataset=='lora':
        indices=np.sort(rng.choice(2000,COUNT,replace=False))
        result=dict(blind_order_indices=indices.tolist(),pool_size=2000)
    else:
        all_ids=[]
        for name,expected in zip(WISIG_PANELS,(600,300,300,300,300,300,300,300),strict=True):
            panel=read(project/'runs'/name/'panel.json')
            if panel['receiver']!=RX['wisig'] or len(panel['physical_ids'])!=expected:
                raise ValueError('Prior receiver-only panel differs')
            all_ids.extend(panel['physical_ids'])
        if len(set(all_ids))!=2700: raise ValueError('Prior panels must be distinct')
        ids=np.asarray(all_ids)
        chosen=ids[rng.choice(len(ids),COUNT,replace=False)]
        reference=np.load(project/'runs'/REFERENCE/'physical_ids.npy',allow_pickle=False)
        lookup={str(value):i for i,value in enumerate(reference)}
        indices=np.asarray([lookup[str(x)] for x in chosen],dtype=np.int64)
        if len(np.unique(indices))!=COUNT: raise ValueError('Selected IDs must be unique in reference')
        result=dict(physical_ids=chosen.tolist(),reference_indices=indices.tolist(),pool_size=2700,
                    source_panels=list(WISIG_PANELS))
    write(root/'panel.json',dict(status='FIXED_BEFORE_PREDICTION',dataset=dataset,receiver=RX[dataset],
        count=COUNT,seed=SELECTION_SEEDS[dataset],target_truth_read=False,historic_exposure=True,**result))


def load_candidate(project,dataset):
    root=Path(project)/'runs'/TRAIN[dataset]
    ckpt=torch.load(root/'model.pt',map_location=DEVICE,weights_only=True);proof=read(root/'fit.json')
    required=dict(status='SOURCE_FROZEN',dataset=dataset,seed=SEEDS[dataset],updates=8000,phase_steps=4000,V_reads=0,target_reads=0)
    required.update(dict(F_frozen=True,U_truth_reads=0,exact_action_reads=0) if dataset=='lora' else
                    dict(F_reads=0,TX_reads=0,pseudo_labels=0))
    if ckpt['proof']!=proof or any(proof.get(k)!=v for k,v in required.items()):
        raise ValueError('Invalid or unauthorized source checkpoint')
    return ckpt['model']


@torch.no_grad()
def predict_lora(rt,panel):
    from experiments.pamf_lora_main.dura_real_gain_r17_fit import boot
    from experiments.pamf_lora_main.w24_native_full import channel_job
    joint,native,old,contract,reader,_,_,_=boot(rt)
    from experiments.pamf_lora_main.dura_real_gain_scratch import LoRaScratchFusion
    from experiments.pamf_lora_main.w24_native_spectral_innovation import SpectralInnovation
    anchor=native.task_model(None,DEVICE); anchor.core.innovation=SpectralInnovation(phase_aware=True).to(DEVICE)
    model=LoRaScratchFusion(anchor).to(DEVICE).eval().requires_grad_(False)
    model.load_state_dict(load_candidate(rt['project'],'lora'),strict=True)
    def decisions(raw):
        y=as_complex(raw);scale=packet_scale(y);z=model(y/scale)*scale
        iq=np.asarray(z.contiguous().view(torch.float32).tolist(),dtype=np.float32).view(np.complex64)
        return np.asarray(joint.classify_aperture(reader,joint.received_aperture(iq,DEVICE)),dtype=np.int16)
    source=Path(old['source_root'])
    if decisions(joint.source_role(source,contract,'U_s')[0][:2]).shape!=(2,):
        raise ValueError('Actual checkpoint source U no-query smoke failed')
    target=Path(rt['native_target_root']);joint.target_contract(target)
    raw=joint.native(target,RX['lora'],2000);indices=np.asarray(panel['blind_order_indices'],dtype=np.int64)
    output={}
    sys.path.insert(0,str(Path(rt['release_root']).resolve()))
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
        for view in VIEWS:
            signals=raw[indices] if view=='clean' else np.stack(list(pool.map(partial(channel_job,view,RX['lora']),
                ((int(i),raw[i]) for i in indices),chunksize=16)))
            output[view]=np.concatenate([decisions(signals[i:i+8]) for i in range(0,COUNT,8)])
            print('LORA_INHERITED_SCREEN',view,len(output[view]),flush=True)
    return output


@torch.no_grad()
def predict_wisig(rt,panel):
    from experiments.pamf_lora_main.dura_real_gain_fit import wisig_models
    from experiments.cric_dura_comparison.bootstrap import numerical_policy
    numerical_policy();project=Path(rt['project']);source,ids,_=wisig_models(project,rt['frozen_sources'])
    from experiments.pamf_unrolled_restore.runtime import load_checkpoint
    from experiments.pamf_lora_main.dura_real_gain_inherited import WiSigInheritedFusion
    path=project/'runs'/WISIG_PARENT/'unroll_unshared/native_map_prior/final.pt'
    anchor,evidence=load_checkpoint(path,DEVICE)
    if (evidence['candidate'],evidence['epoch'],evidence['updates'])!=('unroll_unshared',20,4940):
        raise ValueError('Source R17 differs')
    model=WiSigInheritedFusion(anchor).to(DEVICE).eval().requires_grad_(False)
    model.load_state_dict(load_candidate(project,'wisig'),strict=True)
    original=importlib.import_module('experiments.pamf_unrolled_restore.wisig_anchored_window_source')
    config=read(project/'releases/20261125-phase1-wisig-native-fir-source-m4-r01-release/runtime.json')
    reader=original.tri.reader_factory(config).eval().requires_grad_(False)
    def decisions(raw):
        return np.asarray(original.classify(reader,model(as_complex(raw))).argmax(1).cpu().tolist(),dtype=np.int16)
    if decisions(source[ids[:2]]).shape!=(2,): raise ValueError('Actual checkpoint source U no-query smoke failed')
    reference=project/'runs'/REFERENCE; ids_all=np.load(reference/'physical_ids.npy',allow_pickle=False)
    selected=np.asarray(panel['reference_indices'],dtype=np.int64)
    if ids_all[selected].tolist()!=panel['physical_ids']: raise ValueError('Frozen panel ordering differs')
    output={}
    for view in VIEWS:
        signals=np.load(reference/(view+'.npy'),mmap_mode='r',allow_pickle=False)
        if signals.shape!=(168000,2,256): raise ValueError('Reference IQ shape differs')
        output[view]=np.concatenate([decisions(signals[selected[i:i+64]]) for i in range(0,COUNT,64)])
        print('WISIG_INHERITED_SCREEN',view,len(output[view]),flush=True)
    return output


def predict(rt):
    dataset=rt['dataset'];root=Path(rt['run_root']);panel=read(root/'panel.json')
    if (panel['status'],panel['dataset'],panel['receiver'],panel['count'],panel['seed'])!=('FIXED_BEFORE_PREDICTION',dataset,RX[dataset],COUNT,SELECTION_SEEDS[dataset]):
        raise ValueError('Expected pre-fixed sample panel')
    output=(predict_lora if dataset=='lora' else predict_wisig)(rt,panel)
    if any(value.shape!=(COUNT,) or ((value<0)|(value>=(10 if dataset=='lora' else 6))).any() for value in output.values()):
        raise ValueError('Invalid screen predictions')
    with (root/'screen.npz').open('xb') as stream: np.savez(stream,**output)
    write(root/'screen-frozen.json',dict(status='PREDICTIONS_FROZEN',dataset=dataset,receiver=RX[dataset],
        count=COUNT,views=list(VIEWS),target_truth_read=False,target_fitting=False,historic_exposure=True))


def dispatch(runtime):
    rt=read(runtime);dataset=rt['dataset']
    if dataset not in RUNS or rt['run_id']!=RUNS[dataset]: raise ValueError('Unexpected screen run')
    root=Path(rt['run_root']);root.mkdir(exist_ok=False)
    try:
        select(rt)
        source=Path(rt['project'])/'runs'/TRAIN[dataset]/'state.json'
        while True:
            try: state=read(source)
            except (FileNotFoundError,ValueError): time.sleep(5);continue
            if state['status']=='SOURCE_FROZEN': break
            if state['status'] not in ('SMOKE','FIT'): raise RuntimeError('Source run is not healthy')
            write(root/'state.json',dict(status='WAIT_SOURCE',source_run=TRAIN[dataset],source_pid=state['pid']),exclusive=False)
            time.sleep(30)
        gpu=GPUS[dataset]
        free=dict(tuple(int(v.strip()) for v in row.split(',')) for row in subprocess.check_output(
            ['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True).splitlines())
        if free[gpu]<8192: raise RuntimeError('Insufficient GPU memory for fixed screen')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
        with (root/'predict.log').open('x',encoding='utf-8') as log:
            proc=subprocess.Popen([sys.executable,'-u','-m',__spec__.name,'predict',str(runtime)],env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            write(root/'state.json',dict(status='PREDICT',pid=proc.pid,gpu=gpu),exclusive=False)
            if proc.wait(): raise RuntimeError('Screen prediction failed; preserve partial artifacts')
        write(root/'state.json',dict(status='PREDICTIONS_FROZEN',gpu=gpu),exclusive=False)
    except Exception as error:
        write(root/'state.json',dict(status='FAILED',error=str(error)),exclusive=False);raise


def publish(repo,output,context,ssh_config,dataset):
    from experiments.pamf_lora_main.publish import release,release_commit
    source=read(context);rt={k:source[k] for k in ('project','python','frozen_sources')}
    project=PurePosixPath(rt['project']);runs=project/'runs';releases=project/'releases';run=RUNS[dataset]
    target=releases/'20261122-phase1-lora-full-aligned-data-r01-release/data/target'
    external=([runs/TRAIN[dataset],runs/LORA_ACTION,runs/LORA_GAIN,releases/f'{LORA_GAIN}-release',target]
              if dataset=='lora' else [runs/TRAIN[dataset],runs/WISIG_PARENT,runs/REFERENCE,
                releases/'20261125-phase1-wisig-native-fir-source-m4-r01-release',*[runs/x for x in WISIG_PANELS]])
    rt.update(dataset=dataset,run_id=run,runner=__spec__.name,code_commit=release_commit(repo),
        release_root=str(releases/f'{run}-release'),run_root=str(runs/run),native_target_root=str(target),
        external_releases=[str(p) for p in external])
    release(repo,output,rt,ssh_config)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    for action in ('dispatch','predict'):sub.add_parser(action).add_argument('runtime',type=Path)
    pub=sub.add_parser('publish')
    for field in ('repo','output','context','ssh-config'):pub.add_argument('--'+field,type=Path,required=True)
    pub.add_argument('--dataset',choices=tuple(RUNS),required=True)
    args=vars(parser.parse_args());action=args.pop('action')
    if action=='publish':publish(**args)
    elif action=='dispatch':dispatch(args['runtime'])
    else:predict(read(args['runtime']))
