"""Source-U-only IQ and frozen-reader diagnostic for a fixed LoRa candidate."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
import os
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_lora_probe_action as base
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, LORA_ACTION, LORA_GAIN, as_complex
from experiments.pamf_lora_main.dura_real_gain_packet2d import PacketR17Gain
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_lora_main.dura_real_gain_unroll import fused_anchor_unroll
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus

RUN = '20261128-phase1-lora-2d-source-diagnostic-s2026113321-r01'
PARENT = '20261128-phase1-lora-r07-2d-diverse-s2026113273-r01'
SEED = 2026113321


@torch.no_grad()
def diagnose(rt):
    from leo_practical.channel import normalize_input
    from experiments.pamf_lora_main.w24_native_full import native_full_view
    joint, native, old, contract, reader, _, baseline, _ = base.boot(rt)
    project, root, source = Path(rt['project']), Path(rt['run_root']), Path(old['source_root'])
    parent_root = project/'runs'/PARENT
    checkpoint = torch.load(parent_root/'gain.pt',map_location=DEVICE,weights_only=True)
    proof = read(parent_root/'fit.json')
    if (checkpoint['proof'] != proof or (proof['status'],proof['seed'],proof['updates']) !=
            ('SOURCE_FROZEN',2026113273,1500) or not proof['F_frozen'] or
            any(proof[k] for k in ('U_truth_reads','V_reads','target_reads'))):
        raise ValueError('Expected lawful source-trained fixed 2D candidate')
    gain=PacketR17Gain(1024).to(DEVICE).eval().requires_grad_(False)
    gain.load_state_dict(checkpoint['weights'],strict=True)
    candidate=native.dura_model(project/'runs'/LORA_ACTION,contract,DEVICE).eval().requires_grad_(False)
    candidate.estimator.load_state_dict(checkpoint['estimator'],strict=True)
    packets, receivers, ids, _ = joint.source_role(source,contract,'U_s')
    with np.load(parent_root/'train-source-ids.npz',allow_pickle=False) as train:
        used=train['ids'].copy()
    ancestor_root=project/'runs/20261128-phase1-lora-r07-packet2d-s2026113057-r01'
    with np.load(ancestor_root/'train-source-ids.npz',allow_pickle=False) as train:
        used=np.concatenate((used,train['ids'].copy()))
    rng=np.random.default_rng(SEED)
    selected=np.sort(np.concatenate([rng.choice(np.flatnonzero((receivers==rx)&~np.isin(ids,used)),20,replace=False)
                                     for rx in joint.SOURCE]))
    if len(np.unique(ids[selected])) != 100:
        raise ValueError('Expected 100 distinct source U IDs outside two direct fusion training pools')
    np.savez(root/'source-panel.npz',ids=ids[selected],receivers=receivers[selected])
    clean=np.stack([normalize_input(value)[0] for value in packets[selected]]).astype(np.complex64)
    def generate(i):
        return native_full_view(packets[selected[i]],'practical_low_urban',str(receivers[selected[i]]),
                                str(ids[selected[i]]),'dura-fusion-source-diagnostic-2026113321')
    with ThreadPoolExecutor(max_workers=4) as pool:
        low=np.stack(list(pool.map(generate,range(len(selected)))))

    def restore(raw):
        y=as_complex(raw);scale=packet_scale(y);n=y/scale
        p,_=baseline(n)
        z=fused_anchor_unroll(candidate,gain,n,p)
        return p*scale,z*scale

    def logits(z):
        cpu=np.asarray(z.contiguous().view(torch.float32).tolist(),dtype=np.float32).view(np.complex64)
        return reader(joint.received_aperture(cpu,DEVICE))[0]

    if any(x.shape != (2,8192) for x in restore(clean[:2])):
        raise ValueError('Real checkpoint no-query source smoke failed')
    results={}
    for view,values in (('clean',clean),('practical_low_urban',low)):
        changes=[];relative=[];base_error=[];candidate_error=[]
        for i in range(0,len(values),8):
            p,z=restore(values[i:i+8]);target=as_complex(clean[i:i+8]);den=p.abs().square().mean(-1).clamp_min(1e-12)
            relative.extend(((z-p).abs().square().mean(-1)/den).sqrt().cpu().tolist())
            base_error.extend(((p-target).abs().square().mean(-1)/target.abs().square().mean(-1).clamp_min(1e-12)).cpu().tolist())
            candidate_error.extend(((z-target).abs().square().mean(-1)/target.abs().square().mean(-1).clamp_min(1e-12)).cpu().tolist())
            changes.extend((logits(z).argmax(-1)!=logits(p).argmax(-1)).cpu().tolist())
        relative=np.asarray(relative);base_error=np.asarray(base_error);candidate_error=np.asarray(candidate_error);changes=np.asarray(changes)
        results[view]=dict(count=len(values),reader_argmax_changes=int(changes.sum()),
            relative_edit_median=float(np.median(relative)),relative_edit_p90=float(np.quantile(relative,.9)),
            waveform_nmse_baseline_mean=float(base_error.mean()),waveform_nmse_candidate_mean=float(candidate_error.mean()),
            by_receiver={str(rx):dict(count=int((receivers[selected]==rx).sum()),
                          reader_argmax_changes=int(changes[receivers[selected]==rx].sum())) for rx in joint.SOURCE})
        print('LORA_SOURCE_DIAGNOSTIC',view,len(values),flush=True)
    raw=low[:1]
    for _ in range(3):
        p,z=restore(raw);logits(z)
    times=[];torch.cuda.reset_peak_memory_stats()
    for _ in range(20):
        torch.cuda.synchronize();start=perf_counter();p,z=restore(raw);logits(z);torch.cuda.synchronize()
        times.append((perf_counter()-start)*1000)
    write(root/'diagnostic.json',dict(status='SOURCE_DIAGNOSTIC_COMPLETE',source_U_count=100,
        overlap_with_s3273_and_s3057_training=0,
        inherited_exposure='Frozen E104 and real-gain ancestors may have trained on these source U packets',
        F_access='frozen E104 for source-only diagnostic',TX_truth_reads=0,V_reads=0,target_reads=0,
        results=results,batch1_G_plus_F_ms=dict(median=float(np.median(times)),p90=float(np.quantile(times,.9)),
        includes='packet normalization, baseline gain, R07/2D gain, aperture transfer and frozen reader; warmup 3, repeats 20'),
        peak_cuda_bytes=torch.cuda.max_memory_allocated(),candidate_gain_parameters=sum(x.numel() for x in gain.parameters()),
        interpretation='Source diagnostics only, not target recognition performance'))


def dispatch(runtime):
    rt=read(runtime);root=Path(rt['run_root']);root.mkdir(exist_ok=False)
    try:
        gpu=next(x for x in (5,7,2,3,6,1,4,0) if x in free_gpus())
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
        with (root/'diagnose.log').open('x',encoding='utf-8') as log:
            proc=subprocess.Popen([sys.executable,'-u','-m',__spec__.name,'diagnose',str(runtime)],env=env,
                                  stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        write(root/'state.json',dict(status='DIAGNOSE',pid=proc.pid,gpu=gpu),exclusive=False)
        if proc.wait():raise RuntimeError('Diagnostic failed; preserve outputs')
        write(root/'state.json',dict(status='SOURCE_DIAGNOSTIC_COMPLETE',gpu=gpu),exclusive=False)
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
    for action in ('dispatch','diagnose'):commands.add_parser(action).add_argument('runtime',type=Path)
    pub=commands.add_parser('publish')
    for field in ('repo','output','context','ssh-config'):pub.add_argument('--'+field,type=Path,required=True)
    args=vars(parser.parse_args());action=args.pop('action')
    if action=='publish':publish(**args)
    elif action=='dispatch':dispatch(args['runtime'])
    else:diagnose(read(args['runtime']))
