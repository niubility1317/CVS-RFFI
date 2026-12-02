"""Refit the source-qualified three-stage R17 method, then run both formal matrices."""

import argparse
from collections import Counter
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from time import sleep

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_stationary_prior_formal as formal
from experiments.pamf_lora_main import dura_real_gain_stationary_prior_run as short
from experiments.pamf_lora_main.publish import release, release_commit


RUN = '20261202-phase1-unified-r17-prior-4800-formal-s2026120581-r02'
MODULE = 'experiments.pamf_lora_main.dura_real_gain_stationary_prior_long'
STEPS = 4800
GPU_PRIORITY = (7, 3, 5, 2, 6, 1, 0, 4)
MIN_FREE_MIB = 8192
DATASETS = ('lora', 'wisig')
SHARDS = (0, 1)
JOBS = {f'fit-{dataset}': (dataset, None) for dataset in DATASETS}
JOBS.update({f'{dataset}-{shard}': (dataset, shard) for dataset in DATASETS for shard in SHARDS})
BASE = short.base


def fit_contract(dataset, commit):
    return dict(short.expected(dataset), steps=STEPS, run_id=RUN, code_commit=commit)


def worker_runtime(runtime, dataset):
    return dict(runtime, dataset=dataset, run_root=str(Path(runtime['run_root']) / dataset))


def checked_runtime(path):
    runtime = read(path)
    if runtime['run_id'] != RUN or runtime['runner'] != MODULE or not runtime['code_commit']:
        raise ValueError('Unexpected R17 formal refit identity')
    return runtime


def source_fit(root, dataset, commit):
    proof = read(Path(root) / 'fit.json')
    if any(proof.get(key) != expected for key, expected in fit_contract(dataset, commit).items()):
        raise ValueError('Expected this run’s fixed final source fit')
    return proof


def load_fit(runtime):
    import torch

    root = Path(runtime['run_root'])
    proof = source_fit(root, runtime['dataset'], runtime['code_commit'])
    checkpoint = torch.load(root / 'model.pt', map_location=BASE.DEVICE, weights_only=True)
    if checkpoint['proof'] != proof:
        raise ValueError('Frozen weight and source proof differ')
    return proof, checkpoint['model']


def inventory_query(kind, fields):
    output = subprocess.check_output(
        ['nvidia-smi', f'--query-{kind}={fields}', '--format=csv,noheader,nounits'], text=True)
    return [tuple(field.strip() for field in row.split(',')) for row in output.splitlines() if ',' in row]


def process_start(pid):
    try:
        path = Path('/proc') / str(pid) / 'stat'
        return path.read_text().rpartition(')')[2].split()[19]
    except (OSError, IndexError):
        return None


def training_contexts(inventory, contexts, known_evaluations):
    index = {uuid: int(gpu) for gpu, uuid, _ in inventory}
    for uuid, pid in contexts:
        claim = known_evaluations.get(pid)
        if (claim and index.get(uuid) == claim['gpu'] and process_start(pid) == claim['start']):
            continue
        yield uuid, pid


def eligible_devices(inventory, contexts, own_devices):
    by_index = {int(index): (uuid, int(free)) for index, uuid, free in inventory}
    counts = Counter(uuid for uuid, _ in set(contexts))
    return [index for index in GPU_PRIORITY if index in by_index and index not in own_devices
            and by_index[index][1] >= MIN_FREE_MIB and counts[by_index[index][0]] < 2]


def worker(runtime, name, gpu):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpu):
        raise ValueError('Worker must use its single registered physical GPU')
    dataset, shard = JOBS[name]
    rt = worker_runtime(runtime, dataset)
    if shard is not None:
        formal.predict(rt, shard, gpu=gpu, fit_loader=load_fit, benchmark=True)
        return
    anchor = short.stage.registered.projected.ANCHORS[dataset]
    for smoke in (True, False):
        short.trust.fit(rt, smoke=smoke, anchor=anchor,
                        fit_contract=lambda side: fit_contract(side, rt['code_commit']),
                        prior_learning_rate=short.PRIOR_LR, training_endpoints=short.training_endpoints)


def record_state(path, value):
    temporary = path.with_suffix('.tmp')
    write(temporary, value, exclusive=False)
    temporary.replace(path)


def dispatch(runtime, path, *, check_fit=source_fit, select_devices=eligible_devices):
    run_id, module = runtime['run_id'], runtime['runner']
    root = Path(runtime['run_root'])
    root.mkdir(exist_ok=False)
    for dataset in DATASETS:
        folder = root / dataset
        folder.mkdir()
        if dataset == 'lora':
            (folder / 'predictions').mkdir()

    pending = list(JOBS)
    active, assigned, complete, failures, frozen = {}, {}, set(), {}, set()
    state_path = root / 'state.json'
    try:
        while pending or active:
            for name, process in list(active.items()):
                result = process.poll()
                if result is None:
                    continue
                del active[name]
                if result:
                    failures[name] = result
                    continue
                dataset, shard = JOBS[name]
                rt = worker_runtime(runtime, dataset)
                if shard is None:
                    check_fit(rt['run_root'], dataset, runtime['code_commit'])
                complete.add(name)
                if (shard is not None and dataset not in frozen
                        and all(f'{dataset}-{part}' in complete for part in SHARDS)):
                    formal.freeze(rt, source_run=run_id)
                    frozen.add(dataset)
            if failures and not active:
                raise RuntimeError(f'Formal refit worker failure {failures}; preserved all artifacts')
            ready = [name for name in pending if JOBS[name][1] is None or f'fit-{JOBS[name][0]}' in complete]
            devices = ()
            if ready and not failures:
                inventory = inventory_query('gpu', 'index,uuid,memory.free')
                contexts = inventory_query('compute-apps', 'gpu_uuid,pid')
                queue = training_contexts(inventory, contexts, runtime.get('verified_evaluation_contexts', {}))
                devices = select_devices(inventory, queue, {assigned[name] for name in active})
            for name, gpu in zip(ready, devices):
                command = (sys.executable, '-u', '-m', module, 'worker', str(path), name, str(gpu))
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
                with (root / f'{name}.log').open('x', encoding='utf-8') as log:
                    active[name] = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL,
                                                    stdout=log, stderr=subprocess.STDOUT)
                assigned[name] = gpu
                pending.remove(name)
            if pending or active:
                status = 'DRAINING_AFTER_FAILURE' if failures else 'RUNNING' if active else 'WAIT_ELIGIBLE_GPU'
                record_state(state_path, dict(status=status, run_id=run_id, pending=pending, complete=sorted(complete),
                                              frozen=sorted(frozen), assigned=assigned, failures=failures,
                                              workers={name: dict(pid=process.pid, gpu=assigned[name])
                                                       for name, process in active.items()}))
                sleep(15)
        if frozen != set(DATASETS):
            raise ValueError('Both formal matrices must freeze')
        record_state(state_path, dict(status='PREDICTIONS_FROZEN', run_id=run_id, frozen=sorted(frozen),
                                     assigned=assigned, target_truth_read=False, workers={}))
    except Exception as error:
        record_state(state_path, dict(status='FAILED', run_id=run_id, error=str(error), failures=failures,
                                     pending=pending, complete=sorted(complete), frozen=sorted(frozen),
                                     assigned=assigned, workers={name: dict(pid=process.pid, gpu=assigned[name])
                                                                  for name, process in active.items()}))
        raise


def qualified_scoring(root, *, run_id=RUN):
    state = read(root / 'state.json')
    if (state.get('status'), state.get('run_id'), state.get('target_truth_read')) != (
            'PREDICTIONS_FROZEN', run_id, False):
        raise ValueError('Both complete truth-blind matrices must freeze before scoring')
    formal.qualified_scoring(root / 'lora', root / 'wisig', source_runs=dict.fromkeys(DATASETS, run_id))


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.dura_real_gain_crossfit_screen import REFERENCE

    ctx = read(context)
    rt = {key: ctx[key] for key in ('project', 'python', 'frozen_sources')}
    rt['verified_evaluation_contexts'] = ctx.get('verified_evaluation_contexts', {})
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    full = releases / '20261122-phase1-lora-full-aligned-data-r01-release' / 'data' / 'target'
    dependencies = [releases / f'{BASE.FORMAL_PARENT}-release', full, runs / REFERENCE]
    for dataset in DATASETS:
        cache = runs / short.stage.registered.coverage.RUNS[dataset]
        dependencies.extend((runs / BASE.PARENT / dataset, runs / BASE.CACHE / dataset,
                             cache / 'fit.json', cache / 'legal-source-pairs.pt'))
    rt.update(run_id=RUN, runner=MODULE, code_commit=release_commit(repo),
              release_root=str(releases / f'{RUN}-release'), run_root=str(runs / RUN),
              native_target_root=str(full), external_releases=list(map(str, dependencies)))
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('dispatch').add_argument('runtime', type=Path)
    child = actions.add_parser('worker')
    child.add_argument('runtime', type=Path)
    child.add_argument('name', choices=tuple(JOBS))
    child.add_argument('gpu', type=int, choices=GPU_PRIORITY)
    upload = actions.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        upload.add_argument('--' + name, type=Path, required=True)
    lora = actions.add_parser('score-lora')
    for name in ('root', 'control', 'historical', 'data', 'panel', 'previous', 'output'):
        lora.add_argument('--' + name, type=Path, required=True)
    wisig = actions.add_parser('score-wisig')
    for name in ('project', 'output'):
        wisig.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'publish':
        publish(args.repo, args.output, args.context, args.ssh_config)
    elif args.action == 'score-lora':
        qualified_scoring(args.root)
        formal.score_lora(args.root / 'lora', args.control, args.historical, args.data, args.output,
                          exclude_panel=args.panel, previous=args.previous,
                          previous_source=short.RUNS['lora'])
    elif args.action == 'score-wisig':
        qualified_scoring(args.project / 'runs' / RUN)
        formal.score_wisig(args.project, args.output, candidate_run=f'{RUN}/wisig',
                           exclude_panels=(*short.history('wisig'), short.RUNS['wisig']), expected_excluded=7400,
                           previous_run=formal.RUNS['wisig'], previous_source=short.RUNS['wisig'])
    elif args.action == 'dispatch':
        dispatch(checked_runtime(args.runtime), args.runtime)
    else:
        worker(checked_runtime(args.runtime), args.name, args.gpu)


if __name__ == '__main__':
    main()
