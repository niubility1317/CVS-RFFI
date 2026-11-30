"""Measured source-only batch-one latency after formal predictions freeze."""
import argparse
import importlib
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time
from time import perf_counter

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, WISIG_PARENT, as_complex, wisig_models
from experiments.pamf_lora_main.dura_real_gain_inherited_formal import RUN as FORMAL, TRAIN
from experiments.pamf_lora_main.dura_real_gain_inherited_screen import load_candidate
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus
from experiments.pamf_lora_main.dura_real_gain_scratch_b1 import unique_parameters
from experiments.pamf_restoration.models import complex_iq, pair

RUN='20261130-phase1-wisig-inherited-b1-s2026115105-r02'


def load_benchmark_sources(project, frozen_sources, baseline_loader, source_loader):
    """Bind the archived DURA runtime before the source runtime imports its copy."""
    baseline=baseline_loader(project)
    source,indices,teacher=source_loader(project,frozen_sources)
    return baseline,source,indices,teacher


@torch.no_grad()
def bench(rt):
    from experiments.cric_dura_comparison.bootstrap import numerical_policy
    numerical_policy();project=Path(rt['project'])
    from experiments.pamf_lora_main.dura_real_gain_wisig_dura_screen import load_dura
    baseline,source,indices,_=load_benchmark_sources(project,rt['frozen_sources'],load_dura,wisig_models)
    from experiments.pamf_unrolled_restore.runtime import load_checkpoint
    from experiments.pamf_lora_main.dura_real_gain_inherited import WiSigInheritedFusion
    anchor,proof=load_checkpoint(project/'runs'/WISIG_PARENT/'unroll_unshared/native_map_prior/final.pt',DEVICE)
    if (proof['candidate'],proof['epoch'],proof['updates'])!=('unroll_unshared',20,4940):raise ValueError('Source R17 mismatch')
    model=WiSigInheritedFusion(anchor).to(DEVICE).eval().requires_grad_(False)
    model.load_state_dict(load_candidate(project,'wisig'),strict=True)
    original=importlib.import_module('experiments.pamf_unrolled_restore.wisig_anchored_window_source')
    config=read(project/'releases/20261125-phase1-wisig-native-fir-source-m4-r01-release/runtime.json')
    reader=original.tri.reader_factory(config).eval().requires_grad_(False)
    raw=as_complex(source[indices[:1]])
    def execute(name,with_reader):
        wave=model(raw) if name=='candidate' else complex_iq(baseline(pair(raw))[0].clone())
        return original.classify(reader,wave).argmax(1).cpu().tolist() if with_reader else wave
    order=[(name,flag) for name in ('baseline','candidate') for flag in (False,True)]
    for _ in range(12):
        for name,flag in order:execute(name,flag)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    times={f'{name}/{"G+F" if flag else "G"}':[] for name,flag in order}
    for step in range(40):
        for name,flag in (order if step%2==0 else reversed(order)):
            torch.cuda.synchronize();start=perf_counter();execute(name,flag);torch.cuda.synchronize()
            times[f'{name}/{"G+F" if flag else "G"}'].append(1000*(perf_counter()-start))
    result=dict(status='BENCHMARKED',dataset='wisig',source='one lawful source U packet',target_reads=0,
        precision='FP32 TF32off',warmups=12,trials=40,
        timing_scope='synchronized wall time, GPU input preloaded; same-card frozen reader; GPU may be shared',
        latency_ms={key:dict(median=float(np.median(v)),p95=float(np.quantile(v,.95))) for key,v in times.items()},
        unique_parameter_counts=dict(candidate_G=unique_parameters(model),baseline_G=unique_parameters(baseline.pipeline.model),
            candidate_G_plus_F=unique_parameters(model,reader),reader=unique_parameters(reader)),
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
    write(Path(rt['run_root'])/'b1.json',result)


def dispatch(runtime):
    rt=read(runtime)
    if rt['run_id']!=RUN:raise ValueError('Unexpected benchmark run')
    root=Path(rt['run_root']);root.mkdir(exist_ok=False)
    try:
        formal=Path(rt['project'])/'runs'/FORMAL/'state.json'
        while True:
            try:state=read(formal)
            except (OSError,ValueError):time.sleep(5);continue
            if state['status']=='PREDICTIONS_FROZEN':break
            if state['status']!='PREDICT':raise RuntimeError('Formal prediction not healthy')
            write(root/'state.json',dict(status='WAIT_FORMAL',formal_run=FORMAL),exclusive=False);time.sleep(30)
        available=set(free_gpus());gpu=next((g for g in (0,5,7,6,3,2,1,4) if g in available),None)
        if gpu is None:raise RuntimeError('No GPU with 8192 MiB free')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
        with (root/'bench.log').open('x',encoding='utf-8') as log:
            proc=subprocess.Popen([sys.executable,'-u','-m',__spec__.name,'bench',str(runtime)],
                env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            write(root/'state.json',dict(status='BENCH',pid=proc.pid,gpu=gpu),exclusive=False)
            if proc.wait():raise RuntimeError('Timing failed; preserve artifacts')
        write(root/'state.json',dict(status='BENCHMARKED',gpu=gpu),exclusive=False)
    except Exception as error:
        write(root/'state.json',dict(status='FAILED',error=str(error)),exclusive=False);raise


def publish(repo,output,context,ssh_config):
    from experiments.pamf_lora_main.publish import release,release_commit
    from experiments.pamf_lora_main.dura_real_gain_wisig_dura_screen import R69_RUN,R69_RELEASE
    source=read(context);rt={k:source[k] for k in ('project','python','frozen_sources')}
    project=PurePosixPath(rt['project']);runs=project/'runs';releases=project/'releases'
    external=[runs/TRAIN,runs/FORMAL,runs/WISIG_PARENT,runs/R69_RUN,releases/R69_RELEASE,
              releases/'20261125-phase1-wisig-native-fir-source-m4-r01-release']
    rt.update(run_id=RUN,dataset='wisig',runner=__spec__.name,code_commit=release_commit(repo),
        release_root=str(releases/f'{RUN}-release'),run_root=str(runs/RUN),external_releases=[str(p) for p in external])
    release(repo,output,rt,ssh_config)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    for action in ('dispatch','bench'):sub.add_parser(action).add_argument('runtime',type=Path)
    pub=sub.add_parser('publish')
    for field in ('repo','output','context','ssh-config'):pub.add_argument('--'+field,type=Path,required=True)
    args=vars(p.parse_args());action=args.pop('action')
    if action=='publish':publish(**args)
    elif action=='dispatch':dispatch(args['runtime'])
    else:bench(read(args['runtime']))
