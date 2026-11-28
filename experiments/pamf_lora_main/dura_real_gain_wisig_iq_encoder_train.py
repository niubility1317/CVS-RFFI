"""Train source-only IQ representation and frequency mixture in two phases."""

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
from experiments.pamf_lora_main.dura_real_gain_global_frequency import GlobalFrequencyMix
from experiments.pamf_lora_main.dura_real_gain_frequency_oracle import frequency_oracle_loss
from experiments.pamf_lora_main.dura_real_gain_iq_encoder import IQPacketEncoder, embedding_pair_loss
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus
from experiments.pamf_lora_main.dura_real_gain_wisig_dura_screen import load_dura, R69_RUN, R69_RELEASE
from experiments.pamf_restoration.models import complex_iq, pair

RUN = '20261128-phase1-wisig-iq-encoder-s2026113961-r01'
SEED, STEPS, BATCH = 2026113961, 1500, 20


def fit(rt):
    project = Path(rt['project'])
    dura = load_dura(project)
    source, allowed, r17, _, _ = base.setup(rt)
    torch.manual_seed(SEED)
    gain = GlobalFrequencyMix().to(DEVICE).train()
    cache = project/'runs/20261019-phase1-reception-restoration-selfsup-manysig-m6-r02/cache/epochs'
    views = [np.load(cache/f'{epoch:02d}'/'residual.npy', mmap_mode='r', allow_pickle=False) for epoch in (1,2)]
    scenes = [np.load(cache/f'{epoch:02d}'/'scene.npy', allow_pickle=False) for epoch in (1,2)]
    quantile = [np.load(cache/f'{epoch:02d}'/'quantile.npy', allow_pickle=False) for epoch in (1,2)]
    if any(x.shape != source.shape for x in views) or any(x.shape != (len(source),) for x in (*scenes,*quantile)):
        raise ValueError('Source paired residual cache does not match source order')
    indices = np.intersect1d(allowed, np.flatnonzero((scenes[0]==5)&(scenes[1]==5)&(quantile[0]>=.15)&(quantile[1]>=.15)))
    if len(indices) < BATCH:
        raise ValueError('Insufficient lawful source U paired observations')
    receivers = np.load(cache.parent/'train'/'rx.npy', mmap_mode='r', allow_pickle=False)
    if receivers.shape != (len(source),):
        raise ValueError('Source receiver metadata must match source U order')
    receiver_ids = (1,3,4,6,8)
    pools = {rx: indices[receivers[indices] == rx] for rx in receiver_ids}
    if any(len(pool) < 4 for pool in pools.values()):
        raise ValueError('Each source receiver needs four lawful source U packets')
    rng = np.random.default_rng(SEED)
    encoder = IQPacketEncoder().to(DEVICE).train()
    encoder_optimizer = torch.optim.AdamW(encoder.parameters(), lr=1e-4, weight_decay=1e-4)
    started = monotonic()
    for step in range(1, STEPS+1):
        chosen = np.concatenate([rng.choice(pools[rx],4,replace=False) for rx in receiver_ids])
        raw = [as_complex(view[chosen]) for view in views]
        scales = [packet_scale(x) for x in raw]
        clean_raw = as_complex(source[chosen])
        loss = sum(embedding_pair_loss(encoder, x/scale, clean_raw/scale)
                   for x,scale in zip(raw,scales,strict=True))/2
        encoder_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if step == 1 and (not torch.isfinite(encoder.net[0].weight.grad).all() or
                          not bool(encoder.net[0].weight.grad.norm() > 0)):
            raise ValueError('Source IQ encoder requires finite nonzero gradient')
        norm = torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1., error_if_nonfinite=True)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite source encoder loss')
        encoder_optimizer.step()
        if step == 1 or step % 50 == 0:
            print('WISIG_IQ_ENCODER_FIT',step,float(loss.detach()),float(norm),flush=True)
    encoder_seconds = monotonic()-started
    encoder.eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(gain.parameters(),lr=1e-4,weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=1e-6)
    for step in range(1,STEPS+1):
        chosen = np.concatenate([rng.choice(pools[rx],4,replace=False) for rx in receiver_ids])
        raw = [as_complex(view[chosen]) for view in views]
        scales = [packet_scale(x) for x in raw]
        y = [x/scale for x,scale in zip(raw,scales,strict=True)]
        clean_raw = as_complex(source[chosen])
        clean = [clean_raw/scale for scale in scales]
        with torch.no_grad():
            p = [r17(x)[0] for x in y]
            pc = r17(clean[0])[0]
            d = [complex_iq(dura(pair(x))[0]).clone() for x in y]
            dc = complex_iq(dura(pair(clean[0]))[0]).clone()
        mixed = [gain(x,a,b) for x,a,b in zip(y,d,p,strict=True)]
        outputs = [item[0] for item in mixed]
        weights = [item[1] for item in mixed]
        preserved, _ = gain(clean[0],dc,pc)
        wave = sum((out-target).abs().square().mean() for out,target in zip(outputs,clean,strict=True))/2
        aligned = (outputs[0]*scales[0]-outputs[1]*scales[1]).abs().square().mean()
        keep = (preserved-clean[0]).abs().square().mean()
        smooth = sum((w[:,1:]-w[:,:-1]).square().mean() for w in weights)/2
        # A source-clean oracle supervises which fixed physical branch is closer
        # at each frequency; only IQ is used, never TX or recognizer outputs.
        oracle = [frequency_oracle_loss(w, target, a, b)
                  for w, target, a, b in zip(weights, clean, d, p, strict=True)]
        contrast = sum(embedding_pair_loss(encoder, out, target) for out, target in zip(outputs, clean, strict=True))/2
        loss = sum(oracle)/2 + .25*wave + .5*aligned + 2.*keep + .01*smooth + 2.*contrast
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if step == 1:
            grad = gain.net[-1].weight.grad
            if not torch.isfinite(grad).all() or not bool(grad.norm()>0):
                raise ValueError('Frequency mixture must receive finite nonzero gradient')
        norm = torch.nn.utils.clip_grad_norm_(gain.parameters(),1.,error_if_nonfinite=True)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite source paired-view loss')
        optimizer.step();schedule.step()
        if step==1 or step%50==0:
            print('WISIG_IQ_RESTORE_FIT',step,float(loss.detach()),float(norm),flush=True)
    torch.cuda.synchronize()
    result=dict(status='SOURCE_FROZEN',dataset='wisig',seed=SEED,updates=STEPS,batch=BATCH,
        U_exposures=2*STEPS*BATCH,U_pool=len(indices),source_views_per_exposure=2,
        F_reads=0,TX_reads=0,V_reads=0,target_reads=0,initialization='new seeded global frequency mix',
        physical_restorers='fixed DURA v1 and R17; frozen source-IQ self-supervised encoder',source_receiver_batch='4 U packets per source RX',R02_trainable=False,
        R07_trainable=False,R17_priors_trainable=False,parameters=sum(x.numel() for x in gain.parameters()),
        encoder_updates=STEPS,encoder_parameters=sum(x.numel() for x in encoder.parameters()),
        encoder_seconds=encoder_seconds,seconds=monotonic()-started,peak_cuda_bytes=torch.cuda.max_memory_allocated())
    root=Path(rt['run_root'])
    with (root/'gain.pt').open('xb') as stream:
        torch.save(dict(weights=gain.state_dict(),proof=result),stream)
    with (root/'encoder.pt').open('xb') as stream:
        torch.save(encoder.state_dict(),stream)
    write(root/'fit.json',result)


def dispatch(runtime):
    rt=read(runtime);root=Path(rt['run_root']);root.mkdir(exist_ok=False)
    try:
        gpu=next(x for x in (7,2,3,6,1,4,0,5) if x in free_gpus())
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
        external_releases=[str(runs/x) for x in (base.PARENT,base.ACTION_CACHE_RUN,R69_RUN,
                           '20261019-phase1-reception-restoration-selfsup-manysig-m6-r02')]+[str(releases/R69_RELEASE),str(releases/'20261125-phase1-wisig-native-fir-source-m4-r01-release')])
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
