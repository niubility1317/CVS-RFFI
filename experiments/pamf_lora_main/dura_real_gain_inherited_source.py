"""Train identity-initialized fusion from contract-matched source checkpoints."""
import argparse
import copy
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, as_complex
from experiments.pamf_lora_main.dura_real_gain_multiview_source import SOURCE_SCENES, source_six_views, teacher_loss
from experiments.pamf_restoration.models import complex_iq, pair

RUNS = {'lora': '20261130-phase1-lora-inherited-fusion-s2026115057-r01',
        'wisig': '20261130-phase1-wisig-inherited-fusion-s2026115065-r01'}
SEEDS = {'lora': 2026115057, 'wisig': 2026115065}
GPUS = {'lora': 5, 'wisig': 3}
MIN_FREE_MIB = {'lora': 10240, 'wisig': 4096}
PHASE_STEPS = 4000
STEPS = 2 * PHASE_STEPS


def phase_of(step):
    if not 1 <= step <= STEPS:
        raise ValueError('Step outside registered schedule')
    return 'physical' if step <= PHASE_STEPS else 'joint'


def _optimizer(model, physical, phase):
    if phase == 'physical':
        groups = [{'params': list(physical.parameters()), 'lr': 1e-5}]
    else:
        groups = [{'params': [p for p in model.anchor.parameters() if p.requires_grad], 'lr': 5e-6},
                  {'params': list(physical.parameters()), 'lr': 1e-5},
                  {'params': list(model.gain.parameters()), 'lr': 5e-5}]
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    return optimizer, torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, PHASE_STEPS, eta_min=1e-6)


def _finite_gradient(module):
    grads = [p.grad for p in module.parameters() if p.grad is not None]
    if not grads or not all(torch.isfinite(x).all() for x in grads) or not any(bool(x.norm() > 0) for x in grads):
        raise ValueError('Expected finite nonzero gradient in trained component')


def lora_fit(rt, smoke=False):
    from experiments.pamf_lora_main.dura_real_gain_r17_fit import boot
    from experiments.pamf_lora_main.dura_real_gain_scratch import LoRaScratchFusion
    from experiments.pamf_lora_main.dura_real_gain_no_harm import no_harm_loss
    joint, native, old, contract, reader, tracker, teacher, physical_teacher = boot(rt)
    source = Path(old['source_root'])
    labeled = joint.source_role(source, contract, 'L_s')[0]
    unlabeled = joint.source_role(source, contract, 'U_s')[0]
    labels = joint.training_labels(source, contract)
    if len(labels) != len(labeled):
        raise ValueError('Source L labels differ')
    seed = SEEDS['lora']; rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    generator = torch.Generator(device=DEVICE).manual_seed(seed+1)
    anchor = copy.deepcopy(teacher.model).to(DEVICE)
    model = LoRaScratchFusion(anchor).to(DEVICE)
    model.r17 = copy.deepcopy(physical_teacher).to(DEVICE)
    model.requires_grad_(True).train()
    model.anchor.tracker.requires_grad_(False).eval()
    torch.nn.init.zeros_(model.gain.net[-1].weight)
    torch.nn.init.zeros_(model.gain.net[-1].bias)
    accepted, start, times = 0, monotonic(), {}
    optimizer = scheduler = None
    steps = (1, PHASE_STEPS+1) if smoke else range(1, STEPS+1)
    for step in steps:
        phase = phase_of(step)
        if (step-1) % PHASE_STEPS == 0:
            optimizer, scheduler = _optimizer(model, model.r17, phase)
            phase_start = monotonic()
        li = rng.choice(len(labeled), 2, replace=False)
        ui = rng.choice(len(unlabeled), 2, replace=False)
        clean, observed = native.source_pair(as_complex(np.concatenate((labeled[li], unlabeled[ui]))), generator)[:2]
        with torch.no_grad():
            anchor_target = teacher(observed)[0]
            physical_target = physical_teacher(observed)
            clean_anchor = teacher(clean)[0]
        if phase == 'physical':
            loss = teacher_loss(model.r17(observed), clean, physical_target)
        else:
            output, clean_output = model(observed), model(clean)
            ap, _ = joint.normalize_aperture(tracker.aperture(output))
            logits = reader(ap)[0]
            with torch.no_grad():
                base_ap, _ = joint.normalize_aperture(tracker.aperture(anchor_target))
                baseline_logits = reader(base_ap)[0]
                clean_ap, _ = joint.normalize_aperture(tracker.aperture(clean))
                confidence, pseudo = reader(clean_ap)[0][2:].softmax(-1).max(-1)
            targets = torch.cat((torch.as_tensor(labels[li], device=DEVICE, dtype=torch.long), pseudo))
            active = torch.cat((torch.ones(2, dtype=torch.bool, device=DEVICE), confidence >= .95))
            ce = (F.cross_entropy(logits, targets, reduction='none')*active).sum()/active.sum()
            retention = no_harm_loss(logits, baseline_logits, targets, active)
            keep = (clean_output-clean_anchor).abs().square().mean()
            loss = ce + retention + .1*(output-clean).abs().square().mean() + 2*keep
            loss = loss + .5*teacher_loss(model.r17(observed), clean, physical_target)
            accepted += int(active[2:].sum())
        optimizer.zero_grad(set_to_none=True); loss.backward()
        if (step-1) % PHASE_STEPS == 0:
            _finite_gradient(model.r17)
            if phase == 'joint':
                _finite_gradient(model.anchor.core); _finite_gradient(model.gain.net[-1])
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if not torch.isfinite(loss): raise FloatingPointError('Nonfinite source loss')
        optimizer.step(); scheduler.step()
        if step == 1 or step % 50 == 0: print('LORA_INHERITED_FIT', step, phase, float(loss.detach()), float(norm), flush=True)
        if step % PHASE_STEPS == 0: times[phase] = monotonic()-phase_start
    return model, dict(dataset='lora', seed=seed, updates=STEPS, phase_steps=PHASE_STEPS,
        accepted_pseudolabels=accepted, pseudo_threshold=.95, source_L_pool=len(labeled), source_U_pool=len(unlabeled),
        F_frozen=True, U_truth_reads=0, V_reads=0, target_reads=0, exact_action_reads=0,
        initialization='source native realgain anchor and source R17, then both retrained; zero gain',
        source_channel='generic independent perturbation', phase_times=times,
        seconds=monotonic()-start, peak_cuda_bytes=torch.cuda.max_memory_allocated())


def wisig_fit(rt, smoke=False):
    from experiments.cric_dura_comparison.bootstrap import numerical_policy
    from experiments.pamf_lora_main.dura_real_gain_fit import WISIG_PARENT, wisig_models
    from experiments.pamf_lora_main.dura_real_gain_inherited import WiSigInheritedFusion
    from experiments.pamf_lora_main.dura_real_gain_scratch import _trainable_r17
    numerical_policy(); project = Path(rt['project'])
    source, allowed, teacher = wisig_models(project, rt['frozen_sources'])
    from experiments.pamf_unrolled_restore.runtime import load_checkpoint
    path = project/'runs'/WISIG_PARENT/'unroll_unshared/native_map_prior/final.pt'
    anchor, proof = load_checkpoint(path, DEVICE)
    if (proof['candidate'], proof['epoch'], proof['updates']) != ('unroll_unshared', 20, 4940):
        raise ValueError('Expected target-preceding source-selected R17')
    cache = project/'runs/20261019-phase1-reception-restoration-selfsup-manysig-m6-r02/cache'
    receivers = np.load(cache/'train/rx.npy', mmap_mode='r', allow_pickle=False)
    days = np.load(cache/'train/day.npy', mmap_mode='r', allow_pickle=False)
    if receivers.shape != (len(source),) or days.shape != (len(source),): raise ValueError('Source domains differ')
    seed=SEEDS['wisig']; domains=tuple((rx, day) for rx in (1,3,4,6,8) for day in (1,2,3))
    rng=np.random.default_rng(seed+4); count=1 if smoke else 300
    indices=np.sort(np.concatenate([rng.choice(allowed[(receivers[allowed]==rx)&(days[allowed]==day)], count, replace=False) for rx,day in domains]))
    if len(indices)!=15*count or len(np.unique(indices))!=15*count: raise ValueError('Invalid source U selection')
    pools={(rx,day):np.flatnonzero((receivers[indices]==rx)&(days[indices]==day)) for rx,day in domains}
    prep=monotonic(); views=source_six_views(project,source,indices); prep=monotonic()-prep
    if not smoke:
        with (Path(rt['run_root'])/'train-source-indices.npy').open('xb') as stream: np.save(stream,indices,allow_pickle=False)
    torch.manual_seed(seed); model=WiSigInheritedFusion(anchor).to(DEVICE).requires_grad_(True).train()
    rng=np.random.default_rng(seed); start=monotonic(); times={}; optimizer=scheduler=None
    steps=(1,PHASE_STEPS+1) if smoke else range(1,STEPS+1)
    for step in steps:
        phase=phase_of(step)
        if (step-1)%PHASE_STEPS==0:
            optimizer,scheduler=_optimizer(model,model.physical,phase); phase_start=monotonic()
        selected=np.asarray([rng.choice(pools[x]) for x in domains])
        observed=as_complex(views[(step-1)%len(SOURCE_SCENES)][selected]); clean=as_complex(source[indices[selected]])
        with torch.no_grad(): target=teacher(observed)[0]; clean_target=teacher(clean)[0]
        physical=complex_iq(model.physical(pair(observed)))
        if phase=='physical': loss=teacher_loss(physical,clean,target)
        else:
            output=model(observed); preserved=model(clean)
            loss=teacher_loss(output,clean,target) + 2*(preserved-clean_target).abs().square().mean()
            loss=loss+.5*teacher_loss(physical,clean,target)+.5*teacher_loss(_trainable_r17(model.anchor,observed),clean,target)
        optimizer.zero_grad(set_to_none=True); loss.backward()
        if (step-1)%PHASE_STEPS==0:
            _finite_gradient(model.physical)
            if phase=='joint': _finite_gradient(model.anchor); _finite_gradient(model.gain.net[-1])
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        if not torch.isfinite(loss): raise FloatingPointError('Nonfinite source loss')
        optimizer.step(); scheduler.step()
        if step==1 or step%50==0: print('WISIG_INHERITED_FIT',step,phase,float(loss.detach()),float(norm),flush=True)
        if step%PHASE_STEPS==0: times[phase]=monotonic()-phase_start
    return model,dict(dataset='wisig',seed=seed,updates=STEPS,phase_steps=PHASE_STEPS,U_pool=len(indices),
        F_reads=0,TX_reads=0,pseudo_labels=0,V_reads=0,target_reads=0,source_views=list(SOURCE_SCENES),
        initialization='source-preselected R17 anchor, fresh DURA physical branch, zero gain',
        phase_times=times,preparation_seconds=prep,seconds=monotonic()-start,peak_cuda_bytes=torch.cuda.max_memory_allocated())


def fit(rt, smoke=False):
    dataset=rt['dataset']
    if dataset not in RUNS or rt['run_id']!=RUNS[dataset]: raise ValueError('Unexpected run')
    model, proof=(lora_fit if dataset=='lora' else wisig_fit)(rt,smoke=smoke)
    torch.cuda.synchronize()
    if smoke:
        print('REAL_SOURCE_NO_QUERY_SMOKE_PASS',dataset,flush=True); return
    proof.update(status='SOURCE_FROZEN',parameters=sum(p.numel() for p in model.parameters()))
    root=Path(rt['run_root'])
    with (root/'model.pt').open('xb') as stream: torch.save(dict(model=model.state_dict(),proof=proof),stream)
    write(root/'fit.json',proof)


def dispatch(runtime):
    rt=read(runtime); dataset=rt['dataset']
    if dataset not in RUNS or rt['run_id']!=RUNS[dataset]: raise ValueError('Unexpected run')
    root=Path(rt['run_root']); root.mkdir(exist_ok=False)
    try:
        gpu=GPUS[dataset]
        lines=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True).splitlines()
        free=dict(tuple(int(v.strip()) for v in line.split(',')) for line in lines)
        if free[gpu]<MIN_FREE_MIB[dataset]: raise RuntimeError('Insufficient registered GPU memory')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2')
        for action in ('smoke', 'fit'):
            with (root/f'{action}.log').open('x',encoding='utf-8') as log:
                proc=subprocess.Popen([sys.executable,'-u','-m',__spec__.name,action,str(runtime)],env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                write(root/'state.json',dict(status=action.upper(),pid=proc.pid,gpu=gpu),exclusive=False)
                if proc.wait(): raise RuntimeError(f'Source {action} failed; preserve partial artifacts')
        write(root/'state.json',dict(status='SOURCE_FROZEN',gpu=gpu),exclusive=False)
    except Exception as error:
        write(root/'state.json',dict(status='FAILED',error=str(error)),exclusive=False); raise


def publish(repo,output,context,ssh_config,dataset):
    from experiments.pamf_lora_main.publish import release,release_commit
    from experiments.pamf_lora_main.dura_real_gain_fit import LORA_ACTION,LORA_GAIN,WISIG_PARENT
    source=read(context); rt={k:source[k] for k in ('project','python','frozen_sources')}
    project=PurePosixPath(rt['project']);run=RUNS[dataset];runs=project/'runs';releases=project/'releases'
    external=([runs/LORA_ACTION,runs/LORA_GAIN,releases/f'{LORA_GAIN}-release'] if dataset=='lora' else
              [runs/WISIG_PARENT,runs/'20261019-phase1-reception-restoration-selfsup-manysig-m6-r02/cache',releases/'20261125-phase1-wisig-native-fir-source-m4-r01-release'])
    rt.update(dataset=dataset,run_id=run,runner=__spec__.name,code_commit=release_commit(repo),
        release_root=str(releases/f'{run}-release'),run_root=str(runs/run),external_releases=[str(p) for p in external])
    release(repo,output,rt,ssh_config)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    for action in ('dispatch','fit','smoke'):sub.add_parser(action).add_argument('runtime',type=Path)
    pub=sub.add_parser('publish')
    for field in ('repo','output','context','ssh-config'):pub.add_argument('--'+field,type=Path,required=True)
    pub.add_argument('--dataset',choices=tuple(RUNS),required=True)
    args=vars(parser.parse_args()); action=args.pop('action')
    if action=='publish':publish(**args)
    elif action=='dispatch':dispatch(args['runtime'])
    else:fit(read(args['runtime']),smoke=action=='smoke')
