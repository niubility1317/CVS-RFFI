"""Train source-only WiSig fusion on registered 2450 MHz residual physics."""

import argparse
from pathlib import Path, PurePosixPath
import os
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_wisig_physical_distill as base
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, as_complex
from experiments.pamf_lora_main.dura_real_gain_packet2d import PacketR17Gain
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_lora_main.dura_real_gain_unroll import fused_unroll
from experiments.pamf_lora_main.dura_real_gain_wisig_joint import original_student
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus

RUN = '20261128-phase1-wisig-matched-carrier-s2026113433-r01'
PARENT = '20261128-phase1-wisig-pair-consistency-s2026113297-r01'
SEED, STEPS, BATCH = 2026113433, 1500, 16


def source_residual_views(project, source, indices):
    from concurrent.futures import ThreadPoolExecutor
    from leo_practical.channel import Config
    from leo_practical.batch import apply_leo_practical_channel_batch

    reference = project/'runs/20261019-phase1-reception-restoration-selfsup-manysig-m6-r02/cache/train'
    ids = np.load(reference/'physical_ids.npy', mmap_mode='r', allow_pickle=False)
    rx = np.load(reference/'rx.npy', mmap_mode='r', allow_pickle=False)
    day = np.load(reference/'day.npy', mmap_mode='r', allow_pickle=False)
    if any(len(x) != len(source) for x in (ids, rx, day)):
        raise ValueError('Source metadata differs from source U order')
    cfg = Config(fs_hz=25e6, fc_hz=2450e6, scenario='practical_low_urban',
                 processing_route='residual', mode='post_sync', equalization_enabled=False,
                 reference_snr_db=30., boundary='reflect')
    def generate(item):
        epoch, index = item
        received, _, _ = apply_leo_practical_channel_batch(
            np.asarray(source[index])[None], cfg, seed=2026101901,
            sample_ids=[str(ids[index])], session_ids=[f'rx{rx[index]}:day{day[index]}:eq1'],
            realization_namespace=f'wisig-matched-carrier/source/epoch{epoch:02d}',
            receiver_seed=2026101902, normalize_input_rms=False, return_meta=True)
        return received[0]
    views = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for epoch in (1, 2):
            view = np.stack(list(pool.map(generate, ((epoch, int(i)) for i in indices))))
            if view.shape != (len(indices), *source.shape[1:]) or not np.isfinite(view).all():
                raise ValueError('Invalid matched-carrier source residual observations')
            views.append(view)
            print('WISIG_MATCHED_SOURCE_GENERATED', epoch, len(indices), flush=True)
    return views


def fit(rt):
    project = Path(rt['project'])
    source, allowed, r17, real_gain, _ = base.setup(rt)
    parent_root = project/'runs'/PARENT
    parent = torch.load(parent_root/'gain.pt', map_location=DEVICE, weights_only=True)
    proof = read(parent_root/'fit.json')
    if (parent['proof'] != proof or (proof['status'],proof['seed'],proof['updates']) !=
            ('SOURCE_FROZEN',2026113297,1500) or any(proof[k] for k in ('F_reads','TX_reads','V_reads','target_reads'))):
        raise ValueError('Expected source-only same-contract physical parent')
    model = base.configure_action(original_student(project))
    model.frozen.estimator.load_state_dict(parent['estimator'], strict=True)
    gain = PacketR17Gain(32).to(DEVICE).train()
    gain.load_state_dict(parent['weights'], strict=True)
    cache = project/'runs/20261019-phase1-reception-restoration-selfsup-manysig-m6-r02/cache/epochs'
    scenes = [np.load(cache/f'{epoch:02d}'/'scene.npy', allow_pickle=False) for epoch in (1,2)]
    quantile = [np.load(cache/f'{epoch:02d}'/'quantile.npy', allow_pickle=False) for epoch in (1,2)]
    if any(x.shape != (len(source),) for x in (*scenes,*quantile)):
        raise ValueError('Source paired residual cache does not match source order')
    indices = np.intersect1d(allowed, np.flatnonzero((scenes[0]==5)&(scenes[1]==5)&(quantile[0]>=.15)&(quantile[1]>=.15)))
    if len(indices) < BATCH:
        raise ValueError('Insufficient lawful source U paired observations')
    preparation_started = monotonic()
    views = source_residual_views(project, source, indices)
    preparation_seconds = monotonic() - preparation_started
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    optimizer = torch.optim.AdamW([{'params':model.frozen.estimator.parameters(),'lr':5e-6},
                                   {'params':gain.parameters(),'lr':5e-5}],weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=1e-6)
    started = monotonic()
    for step in range(1,STEPS+1):
        positions = rng.choice(len(indices),BATCH,replace=False)
        chosen = indices[positions]
        raw = [as_complex(view[positions]) for view in views]
        scales = [packet_scale(x) for x in raw]
        y = [x/scale for x,scale in zip(raw,scales,strict=True)]
        clean_raw = as_complex(source[chosen])
        clean = [clean_raw/scale for scale in scales]
        with torch.no_grad():
            p = [r17(x)[0] for x in y]
            pc = r17(clean[0])[0]
            r = [real_gain(x) for x in y]
            rc = real_gain(clean[0])
        outputs = [fused_unroll(model,gain,x,prior,train_action=True) for x,prior in zip(y,r,strict=True)]
        preserved = fused_unroll(model,gain,clean[0],rc,train_action=True)
        wave = sum((out-target).abs().square().mean() for out,target in zip(outputs,clean,strict=True))/2
        retention = sum((out-prior).abs().square().mean() for out,prior in zip(outputs,p,strict=True))/2
        aligned = (outputs[0]*scales[0]-outputs[1]*scales[1]).abs().square().mean()
        keep = (preserved-pc).abs().square().mean()
        loss = wave + .5*aligned + .5*retention + 1.5*keep
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if step == 1:
            grad = gain.net[-1].weight.grad.flatten(1).norm(dim=1)
            action_grads = [x.grad.norm() for x in model.frozen.estimator.parameters() if x.grad is not None]
            if (not torch.isfinite(grad).all() or not bool((grad>0).all()) or not action_grads or
                    not any(bool(torch.isfinite(x) and x>0) for x in action_grads) or
                    any(x.grad is not None for x in model.prior.parameters()) or
                    any(x.grad is not None for x in model.frozen.coarse.parameters())):
                raise ValueError('Only gain and R07 must have finite nonzero gradients')
        norm = torch.nn.utils.clip_grad_norm_([*gain.parameters(),*model.frozen.estimator.parameters()],1.,error_if_nonfinite=True)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite source paired-view loss')
        optimizer.step();schedule.step()
        if step==1 or step%50==0:
            print('WISIG_MATCHED_CARRIER_FIT',step,float(loss.detach()),float(norm),flush=True)
    torch.cuda.synchronize()
    result=dict(status='SOURCE_FROZEN',dataset='wisig',seed=SEED,updates=STEPS,batch=BATCH,
        U_exposures=STEPS*BATCH,U_pool=len(indices),source_views_per_exposure=2,
        F_reads=0,TX_reads=0,V_reads=0,target_reads=0,parent=PARENT,
        source_channel='2450 MHz 25 MHz residual post-sync no EQ',
        channel_preparation_seconds=preparation_seconds,R02_trainable=False,
        R07_trainable=True,R17_priors_trainable=False,parameters=sum(x.numel() for x in gain.parameters()),
        seconds=monotonic()-started,peak_cuda_bytes=torch.cuda.max_memory_allocated())
    root=Path(rt['run_root'])
    with (root/'gain.pt').open('xb') as stream:
        torch.save(dict(weights=gain.state_dict(),estimator=model.frozen.estimator.state_dict(),proof=result),stream)
    write(root/'fit.json',result)


def dispatch(runtime):
    rt=read(runtime);root=Path(rt['run_root']);root.mkdir(exist_ok=False)
    try:
        gpu=next(x for x in (0,6,2,3,1,4,7,5) if x in free_gpus())
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2')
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
        external_releases=[str(runs/x) for x in (PARENT,base.PARENT,base.ACTION_CACHE_RUN,
                           '20261019-phase1-reception-restoration-selfsup-manysig-m6-r02')]+[str(releases/'20261125-phase1-wisig-native-fir-source-m4-r01-release')])
    release(repo,output,rt,ssh_config,archive_extras=('tools/r17_activation_factorization.py',))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);commands=parser.add_subparsers(dest='action',required=True)
    for action in ('dispatch','fit'):commands.add_parser(action).add_argument('runtime',type=Path)
    pub=commands.add_parser('publish')
    for field in ('repo','output','context','ssh-config'):pub.add_argument('--'+field,type=Path,required=True)
    args=vars(parser.parse_args());action=args.pop('action')
    if action=='publish':publish(**args)
    elif action=='dispatch':dispatch(args['runtime'])
    else:fit(read(args['runtime']))
