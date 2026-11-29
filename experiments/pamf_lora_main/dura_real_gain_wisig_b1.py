"""Measure frozen WiSig DURA and fusion inference on one lawful source-U packet."""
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
from experiments.pamf_lora_main.dura_real_gain_fit import as_complex, WISIG_CACHE, WISIG_PACKET, WISIG_PARENT
from experiments.pamf_lora_main.dura_real_gain_frequency_mix import FrequencyMix
from experiments.pamf_lora_main.dura_real_gain_phase_rank import PhaseRankGain
from experiments.pamf_lora_main.dura_real_gain_formal_resources import occupied
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus
from experiments.pamf_lora_main.dura_real_gain_wisig_dura_screen import load_dura, R69_RUN, R69_RELEASE
from experiments.pamf_lora_main.dura_real_gain_wisig_source_groups_target import PARENT, setup
from experiments.pamf_restoration.models import complex_iq, pair

RUN = '20261129-phase1-wisig-fusion-b1-s2026114729-r01'
PHASE = '20261128-phase1-wisig-phase-rank-s2026114633-r01'
BEST = '20261129-phase1-wisig-best-retrain-s2026114697-r01'


def unique_parameters(*modules):
    seen, total = set(), 0
    for module in modules:
        for param in module.parameters():
            if id(param) not in seen:
                seen.add(id(param)); total += param.numel()
    return total


@torch.inference_mode()
def bench(rt):
    from experiments.cric_dura_comparison.bootstrap import numerical_policy
    numerical_policy()
    project, root = Path(rt['project']), Path(rt['run_root'])
    pipeline = load_dura(project)
    source, source_ids, r17, _, _ = setup(rt)
    captured = [cell.cell_contents for cell in (r17.__closure__ or ())
                if isinstance(cell.cell_contents, torch.nn.Module)]
    if len(captured) != 1:
        raise ValueError('Expected the one fixed R17 model underlying the inference function')
    r17_module = captured[0]
    original = importlib.import_module('experiments.pamf_unrolled_restore.wisig_anchored_window_source')
    config = read(project/'releases/20261125-phase1-wisig-native-fir-source-m4-r01-release/runtime.json')
    reader = original.tri.reader_factory(config).eval().requires_grad_(False)
    models = {}
    for name, run, cls, seed in (('phase_gain', PHASE, PhaseRankGain, 2026114633),
                                  ('explored_fusion', BEST, FrequencyMix, 2026114697)):
        folder = project/'runs'/run
        checkpoint = torch.load(folder/'gain.pt', map_location='cuda:0', weights_only=True)
        proof = read(folder/'fit.json')
        if (checkpoint['proof'] != proof or (proof['status'], proof['seed'], proof['updates']) !=
                ('SOURCE_FROZEN', seed, 2000) or any(proof[k] for k in ('F_reads','TX_reads','V_reads','target_reads'))):
            raise ValueError('Expected fixed legal source-only checkpoints')
        model = cls().to('cuda:0').eval().requires_grad_(False)
        model.load_state_dict(checkpoint['weights'], strict=True)
        models[name] = model
    y = as_complex(source[source_ids[:1]])

    def restore(mode):
        restored, = pipeline(pair(y))
        anchor = complex_iq(restored.clone())
        if mode == 'dura': return anchor
        return models[mode](y, anchor, r17(y)[0])[0]

    def execute(mode, with_reader):
        result = restore(mode)
        if with_reader:
            result = original.classify(reader, result).argmax(1).cpu().tolist()
        return result

    order = [(mode, flag) for mode in ('dura','phase_gain','explored_fusion') for flag in (False,True)]
    for _ in range(12):
        for mode, flag in order: execute(mode,flag)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = {f'{mode}/{"G+F" if flag else "G"}': [] for mode,flag in order}
    for step in range(40):
        for mode,flag in (order if step % 2 == 0 else reversed(order)):
            torch.cuda.synchronize(); start = perf_counter()
            execute(mode,flag)
            torch.cuda.synchronize()
            times[f'{mode}/{"G+F" if flag else "G"}'].append(1000*(perf_counter()-start))
    dura = pipeline.pipeline.model
    counts = {'dura': unique_parameters(dura), 'r17': unique_parameters(r17_module),
              'reader': unique_parameters(reader)}
    for name, model in models.items():
        counts[name+'_new_gain'] = unique_parameters(model)
        counts[name+'_complete_G'] = unique_parameters(dura,r17_module,model)
        counts[name+'_complete_G_plus_F'] = unique_parameters(dura,r17_module,model,reader)
    write(root/'b1.json', dict(status='BENCHMARKED', source='one lawful source U packet', target_reads=0,
          precision='FP32 TF32off', graph='DURA v1 Graph/RR', warmups=12, trials=40,
          timing_scope='synchronized wall time; GPU input preloaded; includes Python and output handling; other workloads may share GPU',
          latency_ms={key:dict(median=float(np.median(value)),p95=float(np.quantile(value,.95))) for key,value in times.items()},
          unique_parameter_counts=counts, peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated()))


def dispatch(runtime):
    rt = read(runtime); root = Path(rt['run_root']); root.mkdir(exist_ok=False)
    try:
        available = set(free_gpus()) - occupied(rt['project'], RUN)
        gpu = next(x for x in (4,0,3,1,2,6,5,7) if x in available)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
        with (root/'bench.log').open('x',encoding='utf-8') as log:
            proc = subprocess.Popen([sys.executable,'-u','-m',__spec__.name,'bench',str(runtime)],
                                    env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        write(root/'state.json',dict(status='BENCH',pid=proc.pid,gpu=gpu),exclusive=False)
        if proc.wait(): raise RuntimeError('B1 benchmark failed; preserve outputs')
        write(root/'state.json',dict(status='BENCHMARKED',gpu=gpu),exclusive=False)
    except Exception as error:
        write(root/'state.json',dict(status='FAILED',error=str(error)),exclusive=False)
        raise


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit
    source=read(context); rt={key:source[key] for key in ('project','python','frozen_sources')}
    project=PurePosixPath(rt['project']); runs,releases=project/'runs',project/'releases'
    rt.update(run_id=RUN,runner=__spec__.name,code_commit=release_commit(repo),
              release_root=str(releases/f'{RUN}-release'),run_root=str(runs/RUN),
              external_releases=[str(runs/value) for value in (PHASE,BEST,PARENT,WISIG_CACHE,WISIG_PACKET,WISIG_PARENT,R69_RUN)] +
              [str(releases/R69_RELEASE),str(releases/'20261125-phase1-wisig-native-fir-source-m4-r01-release')])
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
