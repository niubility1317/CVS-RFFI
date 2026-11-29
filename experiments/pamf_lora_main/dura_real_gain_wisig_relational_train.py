"""Train DURA with receiver-normalized source IQ group robustness."""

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
from experiments.pamf_lora_main.dura_real_gain_prior_action_solve import action_prior_dura
from experiments.pamf_lora_main.dura_real_gain_wisig_matched_carrier_train import source_residual_views
from experiments.pamf_lora_main.dura_real_gain_wisig_packet_contrast import pair_contrastive
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus
from experiments.pamf_lora_main.dura_real_gain_wisig_dura_screen import load_dura, R69_RUN, R69_RELEASE
from experiments.pamf_restoration.models import complex_iq, pair

RUN = '20261128-phase1-wisig-relational-source-s2026114489-r01'
SEED, STEPS, BATCH = 2026114489, 3000, 20


def packet_moments(z):
    if z.ndim != 2 or not z.is_complex() or z.shape[-1] != 256:
        raise ValueError('Expected complex 256-point packets')
    normalized=z/(z.abs().square().mean(-1,keepdim=True)+1e-8).sqrt()
    power=normalized.abs().square()
    magnitudes=[power.square().mean(-1),power.pow(3).mean(-1)]
    correlations=[(normalized[:,lag:]*normalized[:,:-lag].conj()).mean(-1) for lag in (1,2,4,8)]
    return torch.stack(magnitudes+[v.real for v in correlations]+[v.imag for v in correlations],dim=-1)


def source_groups(source, indices, receivers, receiver_ids):
    with torch.no_grad():
        features=np.asarray(packet_moments(as_complex(source[indices])).cpu().tolist(),dtype=np.float32)
    if not np.isfinite(features).all() or not np.isin(receivers[indices],receiver_ids).all():
        raise ValueError('Source feature groups require finite IQ and registered receivers')
    standardized=np.empty_like(features)
    for rx in receiver_ids:
        mask=receivers[indices]==rx
        if not mask.any():raise ValueError('Every registered source receiver must contribute')
        part=features[mask]
        standardized[mask]=(part-part.mean(0))/np.maximum(part.std(0),1e-6)
    rng=np.random.default_rng(SEED+11)
    centers=standardized[rng.choice(len(indices),8,replace=False)].copy()
    for _ in range(40):
        groups=((standardized[:,None,:]-centers[None,:,:])**2).sum(-1).argmin(1)
        if any(not (groups==k).any() for k in range(8)):
            raise ValueError('Empty source feature group')
        following=np.stack([standardized[groups==k].mean(0) for k in range(8)])
        if np.allclose(following,centers,rtol=0,atol=1e-7):break
        centers=following
    groups=((standardized[:,None,:]-centers[None,:,:])**2).sum(-1).argmin(1)
    return groups,centers


def group_risk(values, groups):
    if values.ndim!=1 or values.shape!=groups.shape:
        raise ValueError('Expected per-source-packet loss and group')
    means=torch.stack([values[groups==k].mean() for k in range(8) if bool((groups==k).any())])
    return .1*(torch.logsumexp(means/.1,dim=0)-np.log(len(means)))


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
    receivers = np.load(cache.parent/'train'/'rx.npy', mmap_mode='r', allow_pickle=False)
    if receivers.shape != (len(source),):
        raise ValueError('Source receiver metadata must match source U order')
    receiver_ids = (1,3,4,6,8)
    selector = np.random.default_rng(SEED + 4)
    indices = np.sort(np.concatenate([selector.choice(allowed[receivers[allowed] == rx], 1000, replace=False)
                                      for rx in receiver_ids]))
    if len(indices) != 5000 or len(np.unique(indices)) != 5000:
        raise ValueError('Expected 5000 distinct lawful source U packets')
    pools = {rx: indices[receivers[indices] == rx] for rx in receiver_ids}
    if any(len(pool) != 1000 for pool in pools.values()):
        raise ValueError('Each source receiver needs 1000 lawful source U packets')
    preparation_started = monotonic()
    matched_views = source_residual_views(project, source, indices)
    preparation_seconds = monotonic()-preparation_started
    positions = {int(index): i for i,index in enumerate(indices)}
    with torch.no_grad():
        features = np.asarray(packet_moments(as_complex(source[indices])).cpu().tolist(), dtype=np.float32)
    means = np.stack([features[receivers[indices] == rx].mean(0) for rx in receiver_ids])
    deviations = np.stack([features[receivers[indices] == rx].std(0) for rx in receiver_ids])
    deviations = np.maximum(deviations, 1e-6)
    if not np.isfinite(means).all() or not np.isfinite(deviations).all():
        raise ValueError('Source-only receiver feature normalizers must be finite')
    with (Path(rt['run_root'])/'source-relational.npz').open('xb') as stream:
        np.savez(stream, source_indices=indices, means=means, deviations=deviations, receiver_ids=receiver_ids)
    means = torch.tensor(means.tolist(), device=DEVICE, dtype=torch.float32)
    deviations = torch.tensor(deviations.tolist(), device=DEVICE, dtype=torch.float32)
    batch_receivers = torch.arange(len(receiver_ids), device=DEVICE).repeat_interleave(4)
    rng = np.random.default_rng(SEED)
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
        contrast = sum(pair_contrastive(out, target) for out, target in zip(outputs, clean, strict=True))/2
        moments = sum((packet_moments(out)-packet_moments(target)).square().mean()
                      for out,target in zip(outputs,clean,strict=True))/2
        regret_values=sum(((out-target).abs().square().mean(-1) - (ref-target).abs().square().mean(-1)).relu()
                          for out,target,ref in zip(outputs,clean,d,strict=True))/2
        moment_values=sum(((packet_moments(out)-packet_moments(target)).square().mean(-1) -
                           (packet_moments(ref)-packet_moments(target)).square().mean(-1)).relu()
                          for out,target,ref in zip(outputs,clean,d,strict=True))/2
        regret = regret_values.mean()
        moment_regret = moment_values.mean()
        with torch.no_grad():
            clean_features = (packet_moments(clean_raw) - means[batch_receivers]) / deviations[batch_receivers]
            clean_delta = clean_features[:, None, :] - clean_features[None, :, :]
            clean_kernel = torch.exp(-.5 * clean_delta.square().mean(-1))
        relational = 0.
        for out in outputs:
            features_out = (packet_moments(out) - means[batch_receivers]) / deviations[batch_receivers]
            delta = features_out[:, None, :] - features_out[None, :, :]
            kernel = torch.exp(-.5 * delta.square().mean(-1))
            relational = relational + (kernel - clean_kernel).square().mean() / len(outputs)
        loss = wave + .5*aligned + 2.*keep + .01*smooth + .1*contrast + .2*moments + 2.*regret + .2*moment_regret + .5*relational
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
            print('WISIG_SOURCE_GROUPS_FIT',step,float(loss.detach()),float(norm),flush=True)
    torch.cuda.synchronize()
    result=dict(status='SOURCE_FROZEN',dataset='wisig',seed=SEED,updates=STEPS,batch=BATCH,
        U_exposures=STEPS*BATCH,U_pool=len(indices),source_views_per_exposure=2,
        F_reads=0,TX_reads=0,V_reads=0,target_reads=0,initialization='new seeded global frequency mix',
        physical_restorers='DURA v1 initialized R07 estimator and two-stage priors updated; frozen R02, real gain and CG; R17 conditioning',source_receiver_batch='4 U packets per source RX',R02_trainable=False,
        R07_trainable=True,R17_priors_trainable=True,prior_parameters=sum(x.numel() for x in candidate.prior.parameters()),parameters=sum(x.numel() for x in gain.parameters()), action_parameters=sum(x.numel() for x in candidate.frozen.estimator.parameters()),
        source_carrier_hz=2450000000,source_view_route='residual/post_sync/noEQ',moment_loss_weight=.2,packet_regret_weight=2.,moment_regret_weight=.2,reference_path='fixed DURA same eager prior/CG and unit gain', source_relational='receiver-normalized 10-moment pairwise RBF Gram match to source clean IQ; no pseudo labels',source_pool_selection='1000 lawful U per source RX',relational_weight=.5,
        preparation_seconds=preparation_seconds,seconds=monotonic()-started,peak_cuda_bytes=torch.cuda.max_memory_allocated())
    root=Path(rt['run_root'])
    with (root/'gain.pt').open('xb') as stream:
        torch.save(dict(weights=gain.state_dict(),estimator=candidate.frozen.estimator.state_dict(),prior=candidate.prior.state_dict(),proof=result),stream)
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
