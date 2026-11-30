"""Complete Extended prediction on the GPU returned by the original WiSig worker."""

import argparse
from pathlib import Path
import os
import subprocess
import sys
import time

import numpy as np

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_retrain_pair as fresh
from experiments.pamf_lora_main import shared_scratch_formal as base
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus


ORIGINAL = f'20261130-phase1-shared-extended-fresh-formal-s{fresh.SEED}-r01'
RUN = f'20261130-phase1-shared-extended-fresh-formal-s{fresh.SEED}-r02'
TRAIN = fresh.run_id('extended', 'train')
MODULE = 'experiments.pamf_lora_main.shared_extended_parallel_formal'
FROZEN = 'ALL_FORMAL_PREDICTIONS_FROZEN'
GPU = 2
PREFIX_COUNT = 10


def registered_receivers():
    from experiments.pamf_lora_main.w24_native_full import TARGET

    receivers = tuple(TARGET)
    if len(receivers) != 15 or len(set(receivers)) != len(receivers):
        raise ValueError('Expected the 15 registered LoRa receivers')
    return receivers


def load_runtime(runtime):
    rt = read(runtime)
    if (rt['run_id'] != RUN or rt['allowed_gpus'] != [GPU] or rt['cpu_workers'] != 2 or
            type(rt['registered_wisig_pid']) is not int or rt['registered_wisig_pid'] <= 0):
        raise ValueError('Invalid independent suffix runtime or registered GPU handoff')
    project, root = Path(rt['project']), Path(rt['run_root'])
    if root != project/'runs'/RUN:
        raise ValueError('Expected the distinct preregistered formal run root')
    return rt, project, root


def candidate_marker(dataset, receivers=None):
    marker = dict(status='CANDIDATE_PREDICTIONS_FROZEN', dataset=dataset,
                  candidate=TRAIN, truth_read=False)
    if receivers is not None:
        marker['receivers'] = list(receivers)
    return marker


def require_marker(source, dataset, receivers=None):
    if read(source/'complete.json') != candidate_marker(dataset, receivers):
        raise ValueError(f'Invalid frozen candidate marker for {dataset}')


def pid_has_exited(pid):
    try:
        stat = (Path('/proc')/str(pid)/'stat').read_text(encoding='utf-8')
    except FileNotFoundError:
        return True
    return stat.rsplit(')', 1)[1].split()[0] == 'Z'


def wisig_gpu_returned(original, state, pid):
    registered = state.get('workers', {}).get('wisig')
    if registered is not None:
        if registered != pid:
            raise ValueError('The r01 WiSig worker differs from the registered handoff PID')
        return False
    source = original/'candidate'/'wisig'
    if not pid_has_exited(pid) or not (source/'complete.json').is_file():
        return False
    require_marker(source, 'wisig')
    contexts = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid',
                                        '--format=csv,noheader,nounits'], text=True)
    return str(pid) not in {line.strip() for line in contexts.splitlines()} and GPU in free_gpus()


def prefix_closed(log, receivers):
    expected = {f'SCRATCH_FORMAL_PREDICTED lora {rx} {view} {base.formal.LORA_N}'
                for rx in receivers for view in base.formal.VIEWS}
    found = set()
    for line in log.read_text(encoding='utf-8').splitlines():
        if line in expected:
            if line in found:
                raise ValueError(f'Duplicate closed LoRa cell: {line}')
            found.add(line)
    return found == expected


def copy_prediction(source, dest, count, classes):
    values = np.load(source, allow_pickle=False)
    if values.shape != (count,) or values.dtype != np.int16 or values.min() < 0 or values.max() >= classes:
        raise ValueError(f'Invalid candidate prediction array: {source}')
    base.formal.save_array(dest, values)


def close_matrix(root, project, original, all_receivers, prefix, suffix, *, fallback):
    old = original/'candidate'
    shard = root/'suffix'/'candidate'/'lora'
    if (*prefix, *suffix) != all_receivers or len(set(all_receivers)) != len(all_receivers):
        raise ValueError('LoRa partitions must cover each registered receiver exactly once in order')
    original_state = fresh.read_allow_inflight_state(original/'state.json')
    if original_state.get('target_truth_read') is not False or original_state.get('status') == 'FAILED':
        raise ValueError('Original candidate predictions must remain truth-blind and usable')
    if fallback:
        if original_state.get('status') != FROZEN:
            raise ValueError('The original matrix must freeze before fallback reuse')
        require_marker(old/'lora', 'lora')
        parts = ((old/'lora', all_receivers),)
    else:
        if not prefix_closed(original/'lora-worker.log', prefix):
            raise ValueError('All r01 prefix cells must close before reuse')
        require_marker(shard, 'lora', suffix)
        parts = ((old/'lora', prefix), (shard, suffix))
    require_marker(old/'wisig', 'wisig')

    target = root/'candidate'
    for source, receivers in parts:
        for rx in receivers:
            dest = target/'lora'/rx
            dest.mkdir(parents=True, exist_ok=False)
            for view in base.formal.VIEWS:
                copy_prediction(source/rx/(view+'.npy'), dest/(view+'.npy'), base.formal.LORA_N, 10)
    for split, count in base.formal.SPLITS.items():
        source, dest = old/'wisig'/split, target/'wisig'/split
        dest.mkdir(parents=True, exist_ok=False)
        ids = np.load(source/'ids.npy', allow_pickle=False)
        if ids.shape != (count,) or len(np.unique(ids)) != count:
            raise ValueError(f'Invalid WiSig physical IDs: {source}')
        base.formal.save_array(dest/'ids.npy', ids)
        for view in base.formal.VIEWS:
            copy_prediction(source/(view+'.npy'), dest/(view+'.npy'), count, 6)
    for dataset in ('lora', 'wisig'):
        write(target/dataset/'complete.json', candidate_marker(dataset))

    with fresh.formal_scope('extended'):
        base.assemble(root, project)
    write(root/'state.json', dict(status=FROZEN, target_truth_read=False,
          datasets=['lora', 'wisig'], views=list(base.formal.VIEWS), controls_from=base.BASELINE,
          predictions_from=ORIGINAL, lora_suffix='original' if fallback else 'suffix'), exclusive=False)


def worker(runtime):
    rt, _, root = load_runtime(runtime)
    shard = root/'suffix'
    shard.mkdir(exist_ok=False)
    shard_runtime = shard/'runtime.json'
    write(shard_runtime, dict(rt, run_root=str(shard)))
    with fresh.formal_scope('extended'):
        base.worker(shard_runtime, 'lora', receivers=rt['suffix_receivers'])


def retire_suffix(job):
    if job is None or job.poll() is not None:
        return
    job.terminate()
    try:
        job.wait(timeout=10)
    except subprocess.TimeoutExpired:
        job.kill()
        job.wait(timeout=10)


def dispatch(runtime):
    rt, project, root = load_runtime(runtime)
    root.mkdir(exist_ok=False)
    original = project/'runs'/ORIGINAL
    receivers = registered_receivers()
    prefix, suffix = receivers[:PREFIX_COUNT], receivers[PREFIX_COUNT:]
    job = None
    try:
        if read(project/'runs'/TRAIN/'state.json')['status'] != 'SOURCE_FROZEN':
            raise ValueError('Both source-only candidate weights must be frozen')
        original_rt = read(project/'releases'/f'{ORIGINAL}-release'/'runtime.json')
        if any(original_rt[key] != rt[key] for key in ('project', 'frozen_sources')) or (
                original_rt.get('run_id'), original_rt.get('run_root'), original_rt.get('variant'),
                original_rt.get('phase')) != (ORIGINAL, str(original), 'extended', 'formal'):
            raise ValueError('The original release differs from the registered prediction source')

        while True:
            state = fresh.read_allow_inflight_state(original/'state.json')
            if state.get('target_truth_read') is not False or state['status'] == 'FAILED':
                raise RuntimeError('The original truth-blind prediction run failed or exceeded its scope')
            if state['status'] == FROZEN:
                retire_suffix(job)
                close_matrix(root, project, original, receivers, prefix, suffix, fallback=True)
                return
            if job is None and wisig_gpu_returned(original, state, rt['registered_wisig_pid']):
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(GPU), OMP_NUM_THREADS='2',
                           OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
                worker_runtime = root/'worker-runtime.json'
                write(worker_runtime, dict(rt, suffix_receivers=list(suffix)))
                with (root/'lora-suffix-worker.log').open('x', encoding='utf-8') as log:
                    job = subprocess.Popen([sys.executable, '-u', '-m', MODULE, 'worker', str(worker_runtime)],
                                           env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            code = None if job is None else job.poll()
            if code == 0 and prefix_closed(original/'lora-worker.log', prefix):
                close_matrix(root, project, original, receivers, prefix, suffix, fallback=False)
                return
            if job is None:
                status = 'WAIT_WISIG_GPU_RETURN'
            elif code is None:
                status = 'CANDIDATE_PREDICTING'
            elif code == 0:
                status = 'WAIT_LORA_PREFIX'
            else:
                status = 'FALLBACK_WAIT_R01'
            write(root/'state.json', dict(status=status, target_truth_read=False, gpu=GPU,
                  workers={'lora_suffix': job.pid} if job is not None and code is None else {},
                  original=ORIGINAL, suffix_receivers=list(suffix), suffix_exit=code), exclusive=False)
            time.sleep(20)
    except Exception as error:
        write(root/'state.json', dict(status='FAILED', error=str(error), target_truth_read=False), exclusive=False)
        raise
    finally:
        retire_suffix(job)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for phase in ('dispatch', 'worker'):
        actions.add_parser(phase).add_argument('runtime', type=Path)
    args = vars(parser.parse_args())
    action = args.pop('action')
    {'dispatch': dispatch, 'worker': worker}[action](**args)
