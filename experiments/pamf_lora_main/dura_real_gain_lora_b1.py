"""Measure frozen LoRa real-gain and fusion inference on one source-U packet."""
import argparse
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, LORA_ACTION, LORA_GAIN, as_complex
from experiments.pamf_lora_main.dura_real_gain_formal_resources import occupied
from experiments.pamf_lora_main.dura_real_gain_lora_probe_action import boot
from experiments.pamf_lora_main.dura_real_gain_packet2d import PacketR17Gain
from experiments.pamf_lora_main.dura_real_gain_phase_rank import PhaseRankGain
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_lora_main.dura_real_gain_unroll import fused_anchor_unroll
from experiments.pamf_lora_main.dura_real_gain_wisig_b1 import unique_parameters

RUN = '20261129-phase1-lora-fusion-b1-s2026114753-r01'
PHASE = '20261128-phase1-lora-phase-rank-s2026114649-r01'
BEST = '20261129-phase1-lora-best-retrain-s2026114689-r01'


@torch.no_grad()
def bench(rt):
    joint, native, old, contract, reader, _, baseline, r17 = boot(rt)
    project, root = Path(rt['project']), Path(rt['run_root'])
    captured = [cell.cell_contents for cell in (baseline.__closure__ or ())
                if isinstance(cell.cell_contents, torch.nn.Module)]
    if len(captured) != 2:
        raise ValueError('Expected the real-gain model and its action estimator')
    folder = project/'runs'/PHASE
    ck = torch.load(folder/'gain.pt', map_location=DEVICE, weights_only=True)
    proof = read(folder/'fit.json')
    if (ck['proof'] != proof or (proof['status'], proof['seed'], proof['updates']) !=
            ('SOURCE_FROZEN', 2026114649, 3000) or not proof['F_frozen'] or
            any(proof[k] for k in ('U_truth_reads','V_reads','target_reads'))):
        raise ValueError('Expected legal source-only phase gain')
    phase = PhaseRankGain().to(DEVICE).eval().requires_grad_(False)
    phase.load_state_dict(ck['weights'], strict=True)
    folder = project/'runs'/BEST
    ck = torch.load(folder/'gain.pt', map_location=DEVICE, weights_only=True)
    proof = read(folder/'fit.json')
    if (ck['proof'] != proof or (proof['status'], proof['seed'], proof['updates']) !=
            ('SOURCE_FROZEN', 2026114689, 1500) or not proof['F_frozen'] or
            any(proof[k] for k in ('U_truth_reads','V_reads','target_reads'))):
        raise ValueError('Expected legal source-only explored fusion')
    gain = PacketR17Gain(1024).to(DEVICE).eval().requires_grad_(False)
    gain.load_state_dict(ck['weights'], strict=True)
    candidate = native.dura_model(project/'runs'/LORA_ACTION, contract, DEVICE).eval().requires_grad_(False)
    candidate.coarse.load_state_dict(ck['coarse'], strict=True)
    candidate.estimator.load_state_dict(ck['estimator'], strict=True)
    candidate.priors.load_state_dict(ck['priors'], strict=True)
    source = Path(old['source_root'])
    y = as_complex(joint.source_role(source, contract, 'U_s')[0][:1])
    check = y / packet_scale(y)
    torch.testing.assert_close(baseline.model(check), baseline(check)[0], rtol=1e-5, atol=1e-6)

    def restore(mode):
        scale = packet_scale(y); normalized = y / scale
        if mode == 'real_gain_only': return baseline.model(normalized) * scale
        anchor = baseline(normalized)[0]
        if mode == 'real_gain_wrapped': return anchor * scale
        if mode == 'phase_gain': return phase(normalized, anchor, r17(normalized))[0] * scale
        return fused_anchor_unroll(candidate, gain, normalized, anchor) * scale

    def execute(mode, with_reader):
        result = restore(mode)
        if with_reader:
            cpu = np.asarray(result.contiguous().view(torch.float32).tolist(), dtype=np.float32).view(np.complex64)
            result = joint.classify_aperture(reader, joint.received_aperture(cpu, DEVICE))
        return result

    order = [(mode, flag) for mode in ('real_gain_only','real_gain_wrapped','phase_gain','explored_fusion') for flag in (False,True)]
    for _ in range(12):
        for mode,flag in order: execute(mode,flag)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    times = {f'{mode}/{"G+F" if flag else "G"}': [] for mode,flag in order}
    for step in range(40):
        for mode,flag in (order if step % 2 == 0 else reversed(order)):
            torch.cuda.synchronize(); start=perf_counter(); execute(mode,flag); torch.cuda.synchronize()
            times[f'{mode}/{"G+F" if flag else "G"}'].append(1000*(perf_counter()-start))
    counts = {'real_gain_only_G':unique_parameters(baseline.model),
              'real_gain_wrapper_loaded_G':unique_parameters(*captured), 'reader':unique_parameters(reader),
              'r17':unique_parameters(r17), 'phase_gain_new_gain':unique_parameters(phase),
              'explored_fusion_new_gain':unique_parameters(gain),
              'phase_gain_complete_G':unique_parameters(*captured,r17,phase),
              'phase_gain_complete_G_plus_F':unique_parameters(*captured,r17,phase,reader),
              'explored_fusion_complete_G':unique_parameters(*captured,candidate,gain),
              'explored_fusion_complete_G_plus_F':unique_parameters(*captured,candidate,gain,reader)}
    write(root/'b1.json',dict(status='BENCHMARKED',source='one lawful source U packet',target_reads=0,
          precision='FP32 TF32off',warmups=12,trials=40,
          timing_scope='synchronized wall time, GPU input preloaded; G+F includes actual CPU aperture and classifier; other workloads may share GPU',
          latency_ms={key:dict(median=float(np.median(v)),p95=float(np.quantile(v,.95))) for key,v in times.items()},
          unique_parameter_counts=counts,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated()))


def dispatch(runtime):
    rt=read(runtime); root=Path(rt['run_root']); root.mkdir(exist_ok=False)
    try:
        available=set(free_gpus())-occupied(rt['project'],RUN)
        gpu=next(x for x in (3,0,4,1,2,6,5,7) if x in available)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
        with (root/'bench.log').open('x',encoding='utf-8') as log:
            proc=subprocess.Popen([sys.executable,'-u','-m',__spec__.name,'bench',str(runtime)],
                                  env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        write(root/'state.json',dict(status='BENCH',pid=proc.pid,gpu=gpu),exclusive=False)
        if proc.wait(): raise RuntimeError('LoRa B1 benchmark failed; preserve outputs')
        write(root/'state.json',dict(status='BENCHMARKED',gpu=gpu),exclusive=False)
    except Exception as error:
        write(root/'state.json',dict(status='FAILED',error=str(error)),exclusive=False); raise


def publish(repo,output,context,ssh_config):
    from experiments.pamf_lora_main.publish import release,release_commit
    source=read(context); rt={k:source[k] for k in ('project','python','frozen_sources')}
    project=PurePosixPath(rt['project']); runs,releases=project/'runs',project/'releases'
    rt.update(run_id=RUN,runner=__spec__.name,code_commit=release_commit(repo),
              release_root=str(releases/f'{RUN}-release'),run_root=str(runs/RUN),
              external_releases=[str(runs/value) for value in (PHASE,BEST,LORA_ACTION,LORA_GAIN)]+[str(releases/f'{LORA_GAIN}-release')])
    release(repo,output,rt,ssh_config)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); commands=parser.add_subparsers(dest='action',required=True)
    for action in ('dispatch','bench'): commands.add_parser(action).add_argument('runtime',type=Path)
    pub=commands.add_parser('publish')
    for field in ('repo','output','context','ssh-config'): pub.add_argument('--'+field,type=Path,required=True)
    args=vars(parser.parse_args()); action=args.pop('action')
    if action=='publish': publish(**args)
    elif action=='dispatch': dispatch(args['runtime'])
    else: bench(read(args['runtime']))
