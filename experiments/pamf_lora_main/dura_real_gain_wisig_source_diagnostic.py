"""Source-U-only IQ and frozen-reader diagnostic for paired WiSig recovery."""

import argparse
import importlib
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_wisig_physical_distill as base
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, as_complex
from experiments.pamf_lora_main.dura_real_gain_packet2d import PacketR17Gain
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_lora_main.dura_real_gain_unroll import fused_unroll
from experiments.pamf_lora_main.dura_real_gain_wisig_joint import original_student
from experiments.pamf_lora_main.dura_real_gain_wisig_dura_screen import load_dura, R69_RUN, R69_RELEASE
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus
from experiments.pamf_restoration.models import complex_iq, pair

RUN='20261128-phase1-wisig-pair-source-diagnostic-s2026113345-r01'
PARENT='20261128-phase1-wisig-pair-consistency-s2026113297-r01'
SEED=2026113345


@torch.no_grad()
def diagnose(rt):
    project,root=Path(rt['project']),Path(rt['run_root'])
    dura=load_dura(project)
    source,allowed,r17,real_gain,_=base.setup(rt)
    parent_root=project/'runs'/PARENT
    checkpoint=torch.load(parent_root/'gain.pt',map_location=DEVICE,weights_only=True)
    proof=read(parent_root/'fit.json')
    if (checkpoint['proof']!=proof or (proof['status'],proof['seed'],proof['updates'])!=
            ('SOURCE_FROZEN',2026113297,1500) or any(proof[k] for k in ('F_reads','TX_reads','V_reads','target_reads'))):
        raise ValueError('Expected source-only paired-view candidate')
    candidate=original_student(project).eval().requires_grad_(False)
    candidate.frozen.estimator.load_state_dict(checkpoint['estimator'],strict=True)
    gain=PacketR17Gain(32).to(DEVICE).eval().requires_grad_(False)
    gain.load_state_dict(checkpoint['weights'],strict=True)
    original=importlib.import_module('experiments.pamf_unrolled_restore.wisig_anchored_window_source')
    reference=project/'releases/20261125-phase1-wisig-native-fir-source-m4-r01-release'
    reader=original.tri.reader_factory(read(reference/'runtime.json')).eval().requires_grad_(False)
    cache=project/'runs/20261019-phase1-reception-restoration-selfsup-manysig-m6-r02/cache'
    ids=np.load(cache/'train/physical_ids.npy',allow_pickle=False)
    rx=np.load(cache/'train/rx.npy',allow_pickle=False)
    scenes=[np.load(cache/'epochs'/f'{i:02d}'/'scene.npy',allow_pickle=False) for i in (1,2,3)]
    quantile=[np.load(cache/'epochs'/f'{i:02d}'/'quantile.npy',allow_pickle=False) for i in (1,2,3)]
    received=np.load(cache/'epochs/03/residual.npy',mmap_mode='r',allow_pickle=False)
    with np.load(project/'runs'/base.ACTION_CACHE_RUN/'cache/epochs/01/groups.npz',allow_pickle=False) as group:
        parent_pool=group['scene']=='practical_low_urban'
    pair_pool=(scenes[0]==5)&(scenes[1]==5)&(quantile[0]>=.15)&(quantile[1]>=.15)
    eligible=np.intersect1d(allowed,np.flatnonzero(~parent_pool&~pair_pool&(scenes[2]==5)&(quantile[2]>=.15)))
    rng=np.random.default_rng(SEED)
    selected=np.sort(np.concatenate([rng.choice(eligible[rx[eligible]==value],20,replace=False) for value in (1,3,4,6,8)]))
    if len(np.unique(ids[selected]))!=100 or received.shape!=source.shape:
        raise ValueError('Expected 100 unique source U packets with matched cache')
    np.savez(root/'source-panel.npz',ids=ids[selected],rx=rx[selected])

    def outputs(raw):
        y=as_complex(raw);scale=packet_scale(y);n=y/scale
        reference_iq=r17(y)[0]
        dura_iq=complex_iq(dura(pair(y))[0]).clone()
        prior=real_gain(n)
        restored=fused_unroll(candidate,gain,n,prior)*scale
        return reference_iq,dura_iq,restored

    def decision(z):
        return original.classify(reader,z).argmax(1)

    if any(x.shape!=(2,256) for x in outputs(source[selected[:2]])):
        raise ValueError('Real checkpoint no-query source smoke failed')
    results={}
    for view,values in (('clean',source[selected]),('practical_low_urban',received[selected])):
        changed_r=[];changed_d=[];edit=[];base_nmse=[];candidate_nmse=[]
        for i in range(0,100,16):
            a,d,z=outputs(values[i:i+16]);clean=as_complex(source[selected[i:i+16]])
            denom=a.abs().square().mean(-1).clamp_min(1e-12)
            edit.extend(((z-a).abs().square().mean(-1)/denom).sqrt().cpu().tolist())
            truth_power=clean.abs().square().mean(-1).clamp_min(1e-12)
            base_nmse.extend(((a-clean).abs().square().mean(-1)/truth_power).cpu().tolist())
            candidate_nmse.extend(((z-clean).abs().square().mean(-1)/truth_power).cpu().tolist())
            c=decision(z);changed_r.extend((c!=decision(a)).cpu().tolist());changed_d.extend((c!=decision(d)).cpu().tolist())
        changed_r=np.asarray(changed_r);changed_d=np.asarray(changed_d);edit=np.asarray(edit)
        results[view]=dict(count=100,reader_changes_vs_r17=int(changed_r.sum()),reader_changes_vs_dura=int(changed_d.sum()),
            relative_edit_vs_r17_median=float(np.median(edit)),relative_edit_vs_r17_p90=float(np.quantile(edit,.9)),
            waveform_nmse_r17_mean=float(np.mean(base_nmse)),waveform_nmse_candidate_mean=float(np.mean(candidate_nmse)),
            by_receiver={str(value):dict(count=int((rx[selected]==value).sum()),reader_changes_vs_r17=int(changed_r[rx[selected]==value].sum()))
                         for value in (1,3,4,6,8)})
        print('WISIG_SOURCE_DIAGNOSTIC',view,100,flush=True)
    raw=received[selected[:1]]
    def timed():
        y=as_complex(raw);scale=packet_scale(y);n=y/scale;prior=real_gain(n)
        z=fused_unroll(candidate,gain,n,prior)*scale
        decision(z)
    for _ in range(3):timed()
    times=[];torch.cuda.reset_peak_memory_stats()
    for _ in range(20):
        torch.cuda.synchronize();start=perf_counter();timed();torch.cuda.synchronize();times.append((perf_counter()-start)*1000)
    write(root/'diagnostic.json',dict(status='SOURCE_DIAGNOSTIC_COMPLETE',source_U_count=100,
        source_selection='exclude s3169 action-low-urban and s3297 paired-low-urban training pools',
        inherited_exposure='Frozen reader, real-gain and earlier ancestors may have used these source U IDs',
        F_access='frozen Tri-SIG-TIME default head for source-only diagnostic; not training',
        TX_truth_reads=0,V_reads=0,target_reads=0,results=results,
        batch1_G_plus_F_ms=dict(median=float(np.median(times)),p90=float(np.quantile(times,.9)),
        includes='packet normalization, source realgain, R07/2D gain and frozen reader; warmup 3, repeats 20'),
        peak_cuda_bytes=torch.cuda.max_memory_allocated(),candidate_gain_parameters=sum(x.numel() for x in gain.parameters()),
        interpretation='Source diagnostics only, not target recognition performance'))


def dispatch(runtime):
    rt=read(runtime);root=Path(rt['run_root']);root.mkdir(exist_ok=False)
    try:
        gpu=next(x for x in (7,2,3,6,1,4,0,5) if x in free_gpus())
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
        external_releases=[str(runs/x) for x in (PARENT,base.PARENT,base.ACTION_CACHE_RUN,R69_RUN,
                           '20261019-phase1-reception-restoration-selfsup-manysig-m6-r02')]+
                          [str(releases/R69_RELEASE),str(releases/'20261125-phase1-wisig-native-fir-source-m4-r01-release')])
    release(repo,output,rt,ssh_config,archive_extras=('tools/r17_activation_factorization.py',))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);commands=parser.add_subparsers(dest='action',required=True)
    for action in ('dispatch','diagnose'):commands.add_parser(action).add_argument('runtime',type=Path)
    pub=commands.add_parser('publish')
    for field in ('repo','output','context','ssh-config'):pub.add_argument('--'+field,type=Path,required=True)
    args=vars(parser.parse_args());action=args.pop('action')
    if action=='publish':publish(**args)
    elif action=='dispatch':dispatch(args['runtime'])
    else:diagnose(read(args['runtime']))
