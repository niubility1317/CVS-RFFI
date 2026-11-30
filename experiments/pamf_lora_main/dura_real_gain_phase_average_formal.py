"""Predict all registered WiSig packets and views with the promoted four-phase method."""

import argparse
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
from experiments.pamf_lora_main import dura_real_gain_inherited_screen as inherited
from experiments.pamf_lora_main import dura_real_gain_paired_run as paired
from experiments.pamf_lora_main import dura_real_gain_phase_average as average
from experiments.pamf_lora_main import dura_real_gain_split_action_run as split_action
from experiments.pamf_lora_main.dura_real_gain_fit import as_complex
from experiments.pamf_lora_main.dura_real_gain_formal_score import VIEWS, load_vector, score_wisig


RUN = '20261130-phase1-wisig-phase-average-formal-s2026115257-r01'
SCREEN = average.RUNS['wisig']
SOURCE = average.PARENTS['wisig']
EXPOSURE_PANELS = (*inherited.WISIG_PANELS, *(name for name,_ in screen.WISIG_PANELS),
                   split_action.WISIG_RESERVE, SCREEN)
COUNT, BATCH = 168000, 256
GPUS = (3, 5, 6, 0)
SHARDS = ((VIEWS[0], VIEWS[6]), (VIEWS[1], VIEWS[3]), (VIEWS[2], VIEWS[5]), (VIEWS[4],))


def bind(rt):
    numerical_policy()
    runs = Path(rt['project'])/'runs'
    checkpoint = paired.fitted_checkpoint(dict(rt, run_id=SOURCE, run_root=str(runs/SOURCE)))
    _, source, allowed, anchor, physical, reader = paired.models(rt, load_reader=True)
    gain, physical = paired.load_fitted_branch(checkpoint, physical)

    def restore(received):
        base = anchor(received)
        return average.phase_average(base, received, physical, gain)[0]

    def decisions(raw):
        return reader(restore(as_complex(raw)))

    return source, allowed, restore, reader, decisions, checkpoint['proof']


@torch.no_grad()
def smoke(rt):
    source, allowed, restore, reader, decisions, fit = bind(rt)
    samples = source[allowed[:BATCH]]
    baseline = np.concatenate([decisions(samples[i:i+64]) for i in range(0, BATCH, 64)])
    new = decisions(samples)
    if new.shape != (BATCH,) or not np.array_equal(new, baseline):
        raise ValueError('Formal batch must exactly replay 64-packet source decisions')
    print('SOURCE_NO_QUERY_SMOKE_PASS wisig', BATCH, flush=True)
    signal = as_complex(samples[:1])
    for _ in range(12):
        reader(restore(signal))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    recovery, end_to_end = [], []
    for _ in range(40):
        start = monotonic()
        restored = restore(signal)
        torch.cuda.synchronize()
        recovery.append(1000*(monotonic()-start))
        reader(restored)
        torch.cuda.synchronize()
        end_to_end.append(1000*(monotonic()-start))
    timings = {name:dict(median=float(np.median(items)), p95=float(np.quantile(items,.95)))
               for name,items in (('G',recovery),('G_plus_F',end_to_end))}
    write(Path(rt['run_root'])/'b1.json', dict(status='BENCHMARKED', trials=40, warmups=12, timings_ms=timings,
         cuda_allocated_bytes=torch.cuda.max_memory_allocated(), source_only=True,
         fp32_tf32_off=True, gpu=GPUS[0], shared_gpu=True, fit=fit))


@torch.no_grad()
def predict_shard(rt, shard):
    _, _, _, _, decisions, _ = bind(rt)
    project, root = Path(rt['project']), Path(rt['run_root'])
    reference = project/'runs'/screen.REFERENCE
    timings = {}
    for view in SHARDS[shard]:
        raw = np.load(reference/(view+'.npy'), mmap_mode='r', allow_pickle=False)
        if raw.shape != (COUNT,2,256) or raw.dtype != np.float32:
            raise ValueError('Unexpected registered WiSig received observations')
        outfile = root/(view+'.prediction.npy')
        with outfile.open('xb'):
            pass
        result = np.lib.format.open_memmap(outfile, mode='w+', dtype=np.int16, shape=(COUNT,))
        start = monotonic()
        for offset in range(0, COUNT, BATCH):
            end = min(offset+BATCH, COUNT)
            pred = decisions(raw[offset:end])
            if pred.shape != (end-offset,) or pred.dtype != np.int16 or ((pred<0)|(pred>=6)).any():
                raise ValueError('Incomplete WiSig future-independent classification')
            result[offset:end] = pred
            if end % 8192 == 0:
                print('WISIG_FORMAL_PROGRESS', view, end, flush=True)
        result.flush()
        torch.cuda.synchronize()
        timings[view] = monotonic()-start
        print('WISIG_FORMAL_VIEW_COMPLETE', view, COUNT, flush=True)
    write(root/f'shard-{shard}.json', dict(shard=shard, gpu=GPUS[shard], count=COUNT, seconds=timings,
          peak_cuda_bytes=torch.cuda.max_memory_allocated()))


def start_worker(runtime, stage, gpu, logfile, *extra):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    with logfile.open('x', encoding='utf8') as log:
        return subprocess.Popen([sys.executable,'-u','-m',__spec__.name,stage,str(runtime),*extra],
            env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)


def dispatch(runtime):
    rt = read(runtime)
    if rt['run_id'] != RUN:
        raise ValueError('Unexpected WiSig formal run')
    runs, root = Path(rt['project'])/'runs', Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    try:
        release = read(runs/SCREEN/'screen-score.json')
        if (release['status'], release['receiver'], release['count'], release['truth_last'], release['promote']) != (
                'TARGET_SCREEN_SCORED', average.RX['wisig'], average.COUNTS['wisig'], True, True):
            raise ValueError('The registered method has not passed its paired screen')
        available = dict(line.replace(' ', '').split(',') for line in subprocess.check_output(
            ['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'], text=True).splitlines())
        if any(int(available[str(gpu)]) < 8192 for gpu in GPUS):
            raise RuntimeError('Insufficient capacity on a registered GPU')
        reference = runs/screen.REFERENCE
        manifest = read(reference/'manifest.json')
        if (manifest['status'], manifest['count'], manifest['views'], manifest['original_IQ_bytes_reused']) != (
                'FORMAL_REFERENCE_READY', COUNT, list(VIEWS), True):
            raise ValueError('Expected the original registered matched WiSig observation contract')
        smoke_proc = start_worker(runtime, 'smoke', GPUS[0], root/'smoke.log')
        write(root/'state.json', dict(status='SMOKE', pid=smoke_proc.pid, gpu=GPUS[0]))
        if smoke_proc.wait():
            raise RuntimeError('Source smoke failed before formal target IQ')
        ids = np.load(reference/'physical_ids.npy', allow_pickle=False)
        if ids.shape != (COUNT,) or len(np.unique(ids)) != COUNT:
            raise ValueError('Expected the complete physical population')
        np.save(root/'physical_ids.npy', ids, allow_pickle=False)
        workers = [start_worker(runtime,'predict',gpu,root/f'shard-{i}.log',str(i)) for i,gpu in enumerate(GPUS)]
        write(root/'state.json', dict(status='PREDICT', pids=[p.pid for p in workers], gpus=list(GPUS)), exclusive=False)
        exit_codes = [p.wait() for p in workers]
        if any(exit_codes):
            raise RuntimeError(f'Formal worker failure {exit_codes}. Preserve partial artifacts.')
        stats = [read(root/f'shard-{i}.json') for i in range(len(SHARDS))]
        times = {view:elapsed for row in stats for view,elapsed in row['seconds'].items()}
        if set(times) != set(VIEWS):
            raise ValueError('Expected all seven completed views')
        for view in VIEWS:
            load_vector(root/(view+'.prediction.npy'), COUNT, 6)
        write(root/'predictions-frozen.json', dict(status='PREDICTIONS_FROZEN', count=COUNT, views=list(VIEWS),
              modes=['fusion'], TX_truth_reads=0, target_fitting=False, source=SOURCE, promoted_screen=SCREEN,
              rotations=['1','i','-1','-i'], runtime_batch=BATCH, seconds=times, gpu=list(GPUS)))
        write(root/'state.json', dict(status='PREDICTIONS_FROZEN'), exclusive=False)
    except Exception as error:
        write(root/'state.json', dict(status='FAILED', error=str(error)), exclusive=False)
        raise


def score(project, output):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or Path(output).exists():
        raise ValueError('Independent CPU-only scoring with an unused output is required')
    score_wisig(project, output, candidate_run=RUN, exclude_panels=EXPOSURE_PANELS, expected_excluded=6300)


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.dura_real_gain_paired_wisig import source_paths
    from experiments.pamf_lora_main.publish import release, release_commit

    data = read(context)
    rt = {k:data[k] for k in ('project','python','frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    required = source_paths(project) + [runs/screen.REFERENCE, runs/SOURCE/'model.pt', runs/SCREEN/'screen-score.json']
    rt.update(dataset='wisig', run_id=RUN, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases/f'{RUN}-release'), run_root=str(runs/RUN), external_releases=list(map(str,required)))
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch','smoke','predict'):
        command = sub.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name == 'predict':
            command.add_argument('shard', type=int, choices=range(len(SHARDS)))
    pub, truth = sub.add_parser('publish'), sub.add_parser('score')
    for key in ('repo','output','context','ssh-config'):
        pub.add_argument('--'+key, type=Path, required=True)
    for key in ('project','output'):
        truth.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    if args.action in ('publish','score'):
        fields = vars(args).copy()
        del fields['action']
        (publish if args.action=='publish' else score)(**fields)
    elif args.action == 'dispatch':
        dispatch(args.runtime)
    elif args.action == 'predict':
        predict_shard(read(args.runtime), args.shard)
    else:
        smoke(read(args.runtime))
