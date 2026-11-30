"""Full truth-blind WiSig prediction for the source-initialized fusion."""
import argparse
import importlib
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, WISIG_PARENT, as_complex, wisig_models
from experiments.pamf_lora_main.dura_real_gain_inherited_screen import REFERENCE, load_candidate
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus
from experiments.pamf_lora_main.dura_real_gain_scratch_formal import VIEWS

RUN='20261130-phase1-wisig-inherited-formal-s2026115097-r01'
TRAIN='20261130-phase1-wisig-inherited-fusion-s2026115065-r01'
SCREEN='20261130-phase1-wisig-inherited-screen-s2026115081-r01'


@torch.no_grad()
def predict(rt):
    from experiments.cric_dura_comparison.bootstrap import numerical_policy
    numerical_policy(); project=Path(rt['project']);root=Path(rt['run_root'])
    source,source_ids,_=wisig_models(project,rt['frozen_sources'])
    from experiments.pamf_unrolled_restore.runtime import load_checkpoint
    from experiments.pamf_lora_main.dura_real_gain_inherited import WiSigInheritedFusion
    anchor,proof=load_checkpoint(project/'runs'/WISIG_PARENT/'unroll_unshared/native_map_prior/final.pt',DEVICE)
    if (proof['candidate'],proof['epoch'],proof['updates'])!=('unroll_unshared',20,4940):
        raise ValueError('Source R17 mismatch')
    model=WiSigInheritedFusion(anchor).to(DEVICE).eval().requires_grad_(False)
    model.load_state_dict(load_candidate(project,'wisig'),strict=True)
    original=importlib.import_module('experiments.pamf_unrolled_restore.wisig_anchored_window_source')
    config=read(project/'releases/20261125-phase1-wisig-native-fir-source-m4-r01-release/runtime.json')
    reader=original.tri.reader_factory(config).eval().requires_grad_(False)
    def decisions(batch):
        wave=model(as_complex(batch))
        return np.asarray(original.classify(reader,wave).argmax(1).cpu().tolist(),dtype=np.int16)
    if decisions(source[source_ids[:2]]).shape!=(2,):
        raise ValueError('Actual checkpoint source U no-query smoke failed')
    reference=project/'runs'/REFERENCE;manifest=read(reference/'manifest.json')
    if (manifest['status'],manifest['count'],manifest['views'],manifest['original_IQ_bytes_reused'])!=(
            'FORMAL_REFERENCE_READY',168000,list(VIEWS),True):
        raise ValueError('Registered WiSig reference differs')
    physical_ids=np.load(reference/'physical_ids.npy',allow_pickle=False)
    if physical_ids.shape!=(168000,) or len(np.unique(physical_ids))!=168000:
        raise ValueError('Expected unique registered physical IDs')
    np.save(root/'physical_ids.npy',physical_ids,allow_pickle=False)
    times={}
    for view in VIEWS:
        received=np.load(reference/(view+'.npy'),mmap_mode='r',allow_pickle=False)
        if received.shape!=(168000,2,256): raise ValueError('Reference view shape differs')
        output=np.lib.format.open_memmap(root/f'{view}.prediction.npy',mode='w+',dtype=np.int16,shape=(168000,))
        start=monotonic()
        for begin in range(0,168000,128):
            end=min(begin+128,168000);value=decisions(received[begin:end])
            if value.shape!=(end-begin,) or ((value<0)|(value>=6)).any(): raise ValueError('Invalid prediction')
            output[begin:end]=value
            if end%8192==0: print('WISIG_INHERITED_FORMAL_PROGRESS',view,end,flush=True)
        output.flush();torch.cuda.synchronize();times[view]=monotonic()-start
        print('WISIG_INHERITED_FORMAL_VIEW',view,168000,flush=True)
    write(root/'predictions-frozen.json',dict(status='PREDICTIONS_FROZEN',count=168000,
        views=list(VIEWS),modes=['fusion'],TX_truth_reads=0,target_fitting=False,runtime_batch=128,seconds=times))


def dispatch(runtime):
    rt=read(runtime)
    if rt['run_id']!=RUN:raise ValueError('Unexpected formal run')
    root=Path(rt['run_root']);root.mkdir(exist_ok=False)
    try:
        project=Path(rt['project'])
        if read(project/'runs'/TRAIN/'state.json')['status']!='SOURCE_FROZEN':raise ValueError('Source weights not frozen')
        if read(project/'runs'/SCREEN/'screen-frozen.json')['status']!='PREDICTIONS_FROZEN':raise ValueError('Screen not frozen')
        available=set(free_gpus());gpu=next((g for g in (0,5,7,6,3,2,1,4) if g in available),None)
        if gpu is None:raise RuntimeError('No GPU with 8192 MiB free')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
        with (root/'predict.log').open('x',encoding='utf-8') as log:
            proc=subprocess.Popen([sys.executable,'-u','-m',__spec__.name,'predict',str(runtime)],
                env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            write(root/'state.json',dict(status='PREDICT',pid=proc.pid,gpu=gpu),exclusive=False)
            if proc.wait():raise RuntimeError('Formal prediction failed; preserve artifacts')
        write(root/'state.json',dict(status='PREDICTIONS_FROZEN',gpu=gpu),exclusive=False)
    except Exception as error:
        write(root/'state.json',dict(status='FAILED',error=str(error)),exclusive=False);raise


def publish(repo,output,context,ssh_config):
    from experiments.pamf_lora_main.publish import release,release_commit
    source=read(context);rt={k:source[k] for k in ('project','python','frozen_sources')}
    project=PurePosixPath(rt['project']);runs=project/'runs';releases=project/'releases'
    external=[runs/TRAIN,runs/SCREEN,runs/WISIG_PARENT,runs/REFERENCE,
              releases/'20261125-phase1-wisig-native-fir-source-m4-r01-release']
    rt.update(run_id=RUN,dataset='wisig',runner=__spec__.name,code_commit=release_commit(repo),
        release_root=str(releases/f'{RUN}-release'),run_root=str(runs/RUN),external_releases=[str(p) for p in external])
    release(repo,output,rt,ssh_config)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    for action in ('dispatch','predict'):sub.add_parser(action).add_argument('runtime',type=Path)
    pub=sub.add_parser('publish')
    for field in ('repo','output','context','ssh-config'):pub.add_argument('--'+field,type=Path,required=True)
    args=vars(p.parse_args());action=args.pop('action')
    if action=='publish':publish(**args)
    elif action=='dispatch':dispatch(args['runtime'])
    else:predict(read(args['runtime']))
