"""Fixed two-dataset seven-view prediction matrix; never opens target truth."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import multiprocessing
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.cric_dura_comparison.evaluation import VIEWS, handle
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus
from experiments.pamf_lora_main.shared_dura_realgain_run import REFERENCE
from experiments.pamf_lora_main import shared_jointfailure_target as pilot

RUN = '20261129-phase1-shared-jointfailure-formal-s2026112957-r01'
PARENT = pilot.PARENT
SPLITS = {'cross_rx': 126000, 'cross_both': 42000}
MODES = ('direct', 'r17', 'real_gain', 'dura', 'fusion')
LORA_N = 2000


def modes_for(dataset):
    if dataset not in ('lora', 'wisig'):
        raise ValueError('Expected registered dataset')
    return ('direct', 'r17', 'real_gain', 'lora_r69_adapt' if dataset == 'lora' else 'dura_v1', 'fusion')


def validate_matrix(values, views, *, count, classes):
    if set(values) != set(views):
        raise ValueError('Every registered view is required before truth')
    for value in values.values():
        if (value.shape != (len(MODES), count) or value.dtype != np.int16 or
                value.min() < 0 or value.max() >= classes):
            raise ValueError('Invalid frozen predictions')


def exposure_mask(ids, exposed):
    return np.asarray([str(value) not in exposed for value in ids], dtype=bool)


def bind(rt, dataset):
    with pilot.target_scope():
        target = pilot.prior.prior.prior.previous
        return target.bind(rt, dataset)


def save_array(path, value):
    with path.open('xb') as out:
        np.save(out, value, allow_pickle=False)


def worker(runtime, dataset):
    with pilot.target_scope():
        return _worker(runtime, dataset)


@torch.no_grad()
def _worker(runtime, dataset):
    from experiments.cric_dura_comparison.bootstrap import numerical_policy
    numerical_policy()
    rt = read(runtime)
    root, project = Path(rt['run_root']), Path(rt['project'])
    source, ids, decide = bind(rt, dataset)
    if decide(source[np.asarray(ids[:2])]).shape != (5, 2):
        raise ValueError('No-query real-checkpoint formal smoke failed')
    print('JOINT_FORMAL_REAL_CHECKPOINT_SMOKE', dataset, 'PASS', flush=True)
    if dataset == 'lora':
        from experiments.pamf_lora_main import w24_joint_pamf as joint
        from experiments.pamf_lora_main.w24_native_full import TARGET
        target = project/'releases'/'20261122-phase1-lora-full-aligned-data-r01-release'/'data'/'target'
        joint.target_contract(target)
        with ProcessPoolExecutor(max_workers=rt['cpu_workers'], mp_context=multiprocessing.get_context('spawn')) as pool:
            for receiver in TARGET:
                folder = root/'lora'/receiver
                folder.mkdir()
                raw = joint.native(target, receiver, LORA_N)
                for view in VIEWS:
                    if view == 'clean':
                        observation = raw
                    else:
                        jobs = pool.map(partial(joint.channel_job, view, receiver), enumerate(raw), chunksize=16)
                        observation = np.stack(list(jobs))
                    outputs = np.concatenate([decide(observation[i:i+4]) for i in range(0, LORA_N, 4)], axis=1)
                    validate_matrix({view: outputs}, (view,), count=LORA_N, classes=10)
                    save_array(folder/(view+'.npy'), outputs)
                    print('JOINT_FORMAL_PREDICTED', dataset, receiver, view, LORA_N, flush=True)
        write(root/'lora'/'complete.json', dict(status='PREDICTIONS_FROZEN', receivers=list(TARGET),
              count_per_receiver=LORA_N, views=list(VIEWS), modes=list(modes_for('lora')), truth_read=False, candidate=PARENT,
              unavailable_exact_checkpoint_reference=['original fixed DURA v1 under LoRa contract']))
    else:
        cfg = read(project/'runs'/'20261027-phase1-pamf-repl-shuffled-views-m16-r02'/'configs'/
                   'predict__main_split-repl-shuffled_time-3view-s2026092701.json')
        parent = project/'runs'/'20261123-phase1-wisig-r69-paired-main-m6-r01'/'full_views'
        for split, count in SPLITS.items():
            folder = root/'wisig'/split
            folder.mkdir()
            manifest, physical_ids, positions = handle(parent/split, cfg['classes'])
            if manifest['channel'] != 'full/post_sync/noeq' or len(physical_ids) != count:
                raise ValueError('Wrong registered WiSig Main observation contract')
            select = np.arange(count) if positions is None else positions
            save_array(folder/'ids.npy', physical_ids)
            for view in VIEWS:
                path = Path(manifest['clean_ref']) if view == 'clean' else Path(manifest['observations_root'])/(view+'.npy')
                observed = np.load(path, mmap_mode='r', allow_pickle=False)
                if observed.shape[1:] != (2, 256) or observed.dtype != np.float32:
                    raise ValueError('Wrong registered WiSig IQ shape')
                outputs = np.concatenate([decide(observed[select[i:i+32]]) for i in range(0, count, 32)], axis=1)
                validate_matrix({view: outputs}, (view,), count=count, classes=6)
                save_array(folder/(view+'.npy'), outputs)
                print('JOINT_FORMAL_PREDICTED', dataset, split, view, count, flush=True)
        write(root/'wisig'/'complete.json', dict(status='PREDICTIONS_FROZEN', splits=SPLITS,
              views=list(VIEWS), modes=list(modes_for('wisig')), truth_read=False, candidate=PARENT))


def verify_complete(root, project):
    from experiments.pamf_lora_main.w24_native_full import TARGET
    lora = read(root/'lora'/'complete.json')
    expected_lora = dict(status='PREDICTIONS_FROZEN', receivers=list(TARGET), count_per_receiver=LORA_N,
                         views=list(VIEWS), modes=list(modes_for('lora')), truth_read=False, candidate=PARENT,
                         unavailable_exact_checkpoint_reference=['original fixed DURA v1 under LoRa contract'])
    wisig = read(root/'wisig'/'complete.json')
    expected_wisig = dict(status='PREDICTIONS_FROZEN', splits=SPLITS, views=list(VIEWS),
                          modes=list(modes_for('wisig')), truth_read=False, candidate=PARENT)
    if lora != expected_lora or wisig != expected_wisig:
        raise ValueError('Both complete datasets must freeze before truth')
    for rx in TARGET:
        values = {v: np.load(root/'lora'/rx/(v+'.npy'), allow_pickle=False) for v in VIEWS}
        validate_matrix(values, VIEWS, count=LORA_N, classes=10)
    cfg = read(project/'runs'/'20261027-phase1-pamf-repl-shuffled-views-m16-r02'/'configs'/
               'predict__main_split-repl-shuffled_time-3view-s2026092701.json')
    parent = project/'runs'/'20261123-phase1-wisig-r69-paired-main-m6-r01'/'full_views'
    seen = set()
    for split, count in SPLITS.items():
        ids = np.load(root/'wisig'/split/'ids.npy', allow_pickle=False)
        _, registered_ids, _ = handle(parent/split, cfg['classes'])
        if ids.shape != (count,) or not np.array_equal(ids, registered_ids) or len(set(ids.tolist())) != count:
            raise ValueError('Incorrect WiSig physical ID coverage')
        if seen.intersection(ids.tolist()):
            raise ValueError('WiSig formal splits must be physically disjoint')
        seen.update(ids.tolist())
        values = {v: np.load(root/'wisig'/split/(v+'.npy'), allow_pickle=False) for v in VIEWS}
        validate_matrix(values, VIEWS, count=count, classes=6)


def dispatch(runtime):
    rt = read(runtime)
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    for dataset in ('lora', 'wisig'):
        (root/dataset).mkdir()
    try:
        source = Path(rt['project'])/'runs'/PARENT
        pending, jobs, assigned, done = {'lora', 'wisig'}, {}, {}, []
        while pending or jobs:
            state = read(source/'state.json')
            if state['status'] == 'FAILED':
                raise RuntimeError('Frozen source training failed')
            available = [g for g in free_gpus() if g in rt['allowed_gpus'] and g not in assigned.values()]
            for dataset in sorted(pending):
                folder = source/dataset
                if not available or not all((folder/name).is_file() for name in ('fit.json', 'gain.pt', 'prior_last.pt', 'prior_all.pt', 'action.pt', 'real_expert.pt')):
                    continue
                gpu = available.pop(0)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
                with (root/f'{dataset}-worker.log').open('x', encoding='utf-8') as out:
                    jobs[dataset] = subprocess.Popen([sys.executable, '-u', '-m', __spec__.name, 'worker', str(runtime), dataset],
                        env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
                assigned[dataset] = gpu
                pending.remove(dataset)
            for dataset, process in list(jobs.items()):
                code = process.poll()
                if code is not None:
                    if code:
                        raise RuntimeError(f'Formal {dataset} prediction failed: {code}')
                    del jobs[dataset], assigned[dataset]
                    done.append(dataset)
            write(root/'state.json', dict(status='TARGET_PREDICTING' if jobs else 'WAIT_SOURCE_OR_GPU',
                  workers={k:p.pid for k,p in jobs.items()}, gpus=assigned, pending=sorted(pending), completed=done,
                  target_truth_read=False), exclusive=False)
            if pending or jobs:
                time.sleep(10)
        verify_complete(root, Path(rt['project']))
        write(root/'state.json', dict(status='ALL_FORMAL_PREDICTIONS_FROZEN', target_truth_read=False,
              datasets=['lora','wisig'], views=list(VIEWS)), exclusive=False)
    except Exception as error:
        write(root/'state.json', dict(status='FAILED', error=str(error), target_truth_read=False), exclusive=False)
        raise


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit
    source = read(context)
    rt = {k: source[k] for k in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    data = releases/'20261122-phase1-lora-full-aligned-data-r01-release'/'data'/'target'
    rt.update(run_id=RUN, runner=__spec__.name, code_commit=release_commit(repo),
        release_root=str(releases/f'{RUN}-release'), run_root=str(runs/RUN),
        lora_frozen_root=str(runs/pilot.candidate.PARENT), allowed_gpus=[2, 6], cpu_workers=4,
        external_releases=[str(runs/PARENT), str(releases/REFERENCE), str(data),
                           str(runs/'20261123-phase1-wisig-r69-paired-main-m6-r01')])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for action in ('dispatch', 'worker'):
        child = actions.add_parser(action)
        child.add_argument('runtime', type=Path)
        if action == 'worker':
            child.add_argument('dataset', choices=('lora', 'wisig'))
    pub = actions.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+field, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    if action == 'dispatch':
        dispatch(args['runtime'])
    elif action == 'worker':
        worker(**args)
    else:
        publish(**args)
