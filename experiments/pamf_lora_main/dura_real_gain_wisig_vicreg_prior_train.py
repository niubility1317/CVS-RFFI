"""Train source-U noncontrastive IQ encoder and DURA restoration."""

import argparse
import copy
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
from experiments.pamf_lora_main.dura_real_gain_global_scale import GlobalDuraScale
from experiments.pamf_lora_main.dura_real_gain_iq_encoder import IQPacketEncoder
from experiments.pamf_lora_main.dura_real_gain_prior_action_solve import action_prior_dura
from experiments.pamf_lora_main.dura_real_gain_wisig_matched_carrier_train import source_residual_views
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus
from experiments.pamf_lora_main.dura_real_gain_wisig_dura_screen import load_dura, R69_RUN, R69_RELEASE
from experiments.pamf_restoration.models import complex_iq, pair

RUN = '20261128-phase1-wisig-vicreg-prior-s2026114305-r01'
SEED, STEPS, BATCH = 2026114305, 1500, 20


def packet_moments(z):
    if z.ndim != 2 or not z.is_complex() or z.shape[-1] != 256:
        raise ValueError('Expected complex 256-point packets')
    normalized=z/(z.abs().square().mean(-1,keepdim=True)+1e-8).sqrt()
    power=normalized.abs().square()
    magnitudes=[power.square().mean(-1),power.pow(3).mean(-1)]
    correlations=[(normalized[:,lag:]*normalized[:,:-lag].conj()).mean(-1) for lag in (1,2,4,8)]
    return torch.stack(magnitudes+[v.real for v in correlations]+[v.imag for v in correlations],dim=-1)


def noncontrastive_loss(a, b):
    if a.ndim != 2 or a.shape != b.shape or len(a) < 2:
        raise ValueError('Expected paired nonempty source embeddings')
    align=(a-b).square().mean()
    def regularizer(z):
        centered=z-z.mean(0,keepdim=True)
        variance=(centered.square().mean(0)+1e-4).sqrt()
        variance_loss=torch.relu(.1-variance).mean()
        cov=centered.T@centered/(len(z)-1)
        offdiag=cov-torch.diag_embed(torch.diagonal(cov))
        return variance_loss+.1*offdiag.square().mean()
    return 5.*align+(regularizer(a)+regularizer(b))/2


def fit(rt):
    project = Path(rt['project'])
    dura = load_dura(project)
    candidate = copy.deepcopy(dura.pipeline.model).eval().requires_grad_(False)
    reference = copy.deepcopy(dura.pipeline.model).eval().requires_grad_(False)
    candidate.frozen.estimator.requires_grad_(True)
    candidate.prior.requires_grad_(True)
    source, allowed, r17, _, _ = base.setup(rt)
    torch.manual_seed(SEED)
    gain = GlobalDuraScale().to(DEVICE).train()
    unit_gain = GlobalDuraScale().to(DEVICE).eval().requires_grad_(False)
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
    preparation_started = monotonic()
    matched_views = source_residual_views(project, source, indices)
    preparation_seconds = monotonic()-preparation_started
    positions = {int(index): i for i,index in enumerate(indices)}
    rng = np.random.default_rng(SEED)
    encoder = IQPacketEncoder().to(DEVICE).train()
    encoder_opt = torch.optim.AdamW(encoder.parameters(),lr=1e-4,weight_decay=1e-4)
    encoder_start = monotonic()
    for step in range(1,STEPS+1):
        chosen = np.concatenate([rng.choice(pools[rx],4,replace=False) for rx in receiver_ids])
        selected_positions = np.asarray([positions[int(index)] for index in chosen],dtype=np.int64)
        raw = [as_complex(view[selected_positions]) for view in matched_views]
        scales = [packet_scale(x) for x in raw]
        clean_raw = as_complex(source[chosen])
        encoder_loss = sum(noncontrastive_loss(encoder(x/scale),encoder(clean_raw/scale))
                           for x,scale in zip(raw,scales,strict=True))/2
        encoder_opt.zero_grad(set_to_none=True);encoder_loss.backward()
        if step==1 and (encoder.net[0].weight.grad is None or not torch.isfinite(encoder.net[0].weight.grad).all()
                         or not bool(encoder.net[0].weight.grad.norm()>0)):
            raise ValueError('Source IQ encoder must have finite nonzero gradient')
        if not torch.isfinite(encoder_loss):raise FloatingPointError('Nonfinite source encoder loss')
        encoder_norm=torch.nn.utils.clip_grad_norm_(encoder.parameters(),1.,error_if_nonfinite=True)
        encoder_opt.step()
        if step==1 or step%50==0:print('WISIG_VICREG_ENCODER_FIT',step,float(encoder_loss.detach()),float(encoder_norm),flush=True)
    encoder_seconds=monotonic()-encoder_start
    encoder.eval().requires_grad_(False)
    diagnostic_indices=np.concatenate([pools[rx][:min(40,len(pools[rx]))] for rx in receiver_ids])
    with torch.no_grad():
        diagnostic_iq=as_complex(source[diagnostic_indices])
        diagnostic_z=encoder(diagnostic_iq/packet_scale(diagnostic_iq))
        diagnostic_std=diagnostic_z.std(0,unbiased=False)
        diagnostic_mean_std=float(diagnostic_std.mean())
        diagnostic_min_std=float(diagnostic_std.min())
        diagnostic_max_std=float(diagnostic_std.max())
    optimizer = torch.optim.AdamW([{'params':gain.parameters(),'lr':1e-4},{'params':candidate.frozen.estimator.parameters(),'lr':1e-5},{'params':candidate.prior.parameters(),'lr':1e-5}],weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=1e-6)
    started = monotonic()
    for step in range(1,STEPS+1):
        chosen = np.concatenate([rng.choice(pools[rx],4,replace=False) for rx in receiver_ids])
        selected_positions = np.asarray([positions[int(index)] for index in chosen],dtype=np.int64)
        raw = [as_complex(view[selected_positions]) for view in matched_views]
        scales = [packet_scale(x) for x in raw]
        y = [x/scale for x,scale in zip(raw,scales,strict=True)]
        clean_raw = as_complex(source[chosen])
        clean = [clean_raw/scale for scale in scales]
        with torch.no_grad():
            p = [r17(x)[0] for x in y]
            pc = r17(clean[0])[0]
            d = [action_prior_dura(reference,unit_gain,x,b)[0] for x,b in zip(y,p,strict=True)]
            dc = action_prior_dura(reference,unit_gain,clean[0],pc)[0]
        mixed = [action_prior_dura(candidate,gain,x,b) for x,b in zip(y,p,strict=True)]
        outputs = [item[0] for item in mixed]
        weights = [item[1] for item in mixed]
        preserved, _ = action_prior_dura(candidate,gain,clean[0],pc)
        wave = sum((out-target).abs().square().mean() for out,target in zip(outputs,clean,strict=True))/2
        aligned = (outputs[0]*scales[0]-outputs[1]*scales[1]).abs().square().mean()
        keep = (preserved-dc).abs().square().mean()
        smooth = sum((w[:,1:]-w[:,:-1]).square().mean() for group in weights for w in group)/4
        moments = sum((packet_moments(out)-packet_moments(target)).square().mean()
                      for out,target in zip(outputs,clean,strict=True))/2
        regret = sum((((out-target).abs().square().mean(-1) - (reference-target).abs().square().mean(-1)).relu()).mean()
                     for out,target,reference in zip(outputs,clean,d,strict=True))/2
        moment_regret = sum((((packet_moments(out)-packet_moments(target)).square().mean(-1) -
                              (packet_moments(reference)-packet_moments(target)).square().mean(-1)).relu()).mean()
                            for out,target,reference in zip(outputs,clean,d,strict=True))/2
        embedding = sum((encoder(out)-encoder(target).detach()).square().sum(-1).mean()
                        for out,target in zip(outputs,clean,strict=True))/2
        loss = wave + .5*aligned + 2.*keep + .01*smooth + .2*moments + 2.*regret + .2*moment_regret + .2*embedding
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if step == 1:
            grad = gain.net[-1].weight.grad
            action_grads = [p.grad for p in candidate.frozen.estimator.parameters() if p.grad is not None]
            prior_grads = [p.grad for p in candidate.prior.parameters() if p.grad is not None]
            if (not torch.isfinite(grad).all() or not bool(grad.norm()>0) or not action_grads or not prior_grads or
                not all(torch.isfinite(g).all() for g in action_grads+prior_grads) or
                not any(bool(g.norm()>0) for g in action_grads) or not any(bool(g.norm()>0) for g in prior_grads) or
                any(p.grad is not None for p in candidate.frozen.coarse.parameters())):
                raise ValueError('Gain, channel estimator and priors must receive finite nonzero gradients; coarse stays frozen')
        norm = torch.nn.utils.clip_grad_norm_([*gain.parameters(),*candidate.frozen.estimator.parameters(),*candidate.prior.parameters()],1.,error_if_nonfinite=True)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite source paired-view loss')
        optimizer.step();schedule.step()
        if step==1 or step%50==0:
            print('WISIG_VICREG_PRIOR_FIT',step,float(loss.detach()),float(norm),flush=True)
    torch.cuda.synchronize()
    result=dict(status='SOURCE_FROZEN',dataset='wisig',seed=SEED,updates=STEPS,batch=BATCH,
        U_exposures=2*STEPS*BATCH,U_pool=len(indices),source_views_per_exposure=2,
        F_reads=0,TX_reads=0,V_reads=0,target_reads=0,initialization='new seeded global frequency mix',
        physical_restorers='DURA v1 initialized R07 estimator and two-stage priors updated; frozen R02, real gain and CG; R17 conditioning',source_receiver_batch='4 U packets per source RX',R02_trainable=False,
        R07_trainable=True,R17_priors_trainable=True,prior_parameters=sum(x.numel() for x in candidate.prior.parameters()),parameters=sum(x.numel() for x in gain.parameters()), action_parameters=sum(x.numel() for x in candidate.frozen.estimator.parameters()),
        source_carrier_hz=2450000000,source_view_route='residual/post_sync/noEQ',moment_loss_weight=.2,packet_regret_weight=2.,moment_regret_weight=.2,reference_path='fixed DURA same eager prior/CG and unit gain',encoder_updates=STEPS,encoder_parameters=sum(x.numel() for x in encoder.parameters()),encoder_seconds=encoder_seconds,encoder_loss='noncontrastive alignment variance covariance',embedding_weight=.2,encoder_diagnostic_source_count=len(diagnostic_indices),encoder_diagnostic_mean_std=diagnostic_mean_std,encoder_diagnostic_min_std=diagnostic_min_std,encoder_diagnostic_max_std=diagnostic_max_std,
        preparation_seconds=preparation_seconds,seconds=monotonic()-started,peak_cuda_bytes=torch.cuda.max_memory_allocated())
    root=Path(rt['run_root'])
    with (root/'gain.pt').open('xb') as stream:
        torch.save(dict(weights=gain.state_dict(),estimator=candidate.frozen.estimator.state_dict(),prior=candidate.prior.state_dict(),proof=result),stream)
    with (root/'encoder.pt').open('xb') as stream:
        torch.save(encoder.state_dict(),stream)
    write(root/'fit.json',result)


def dispatch(runtime):
    rt=read(runtime);root=Path(rt['run_root']);root.mkdir(exist_ok=False)
    try:
        gpu=next(x for x in (0,7,2,3,6,1,4,5) if x in free_gpus())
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
