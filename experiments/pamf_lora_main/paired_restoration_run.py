"""Run paired source-only fits and automatically freeze/score each method."""

import argparse
from collections import Counter
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.publish import release, release_commit


RUN = '20261203-phase1-crossdata-standalone-fusion-s2026120301-r01'
MODULE = 'experiments.pamf_lora_main.paired_restoration_run'
DATASETS = ('lora', 'wisig')
METHODS = ('dura', 'physical', 'gain', 'fusion')
PRIORITY = (7, 3, 5, 2, 1, 0, 6, 4)


def job_paths(root, dataset):
    folder = Path(root) / dataset
    return dict(cache=folder / 'generic-source.pt', dura=folder / 'dura.pt', physical=folder / 'physical.pt',
                gain=folder / 'gain.pt', fusion=folder / 'fusion')


def worker(runtime, job):
    from experiments.pamf_lora_main.paired_restoration_training import prepare_source, fit_standalone, fit_fusion
    from experiments.pamf_lora_main.paired_restoration_predict import predict
    from experiments.pamf_lora_main.paired_restoration_score import score, compare

    action, dataset, *suffix = job.split(':')
    if dataset not in DATASETS:
        raise ValueError('Unexpected dataset')
    root = Path(runtime['run_root'])
    paths = job_paths(root, dataset)
    if action == 'prepare':
        prepare_source(runtime, dataset, paths['cache'])
    elif action == 'fit' and suffix[0] in ('dura', 'physical', 'gain'):
        fit_standalone(runtime, dataset, suffix[0], paths['cache'], paths[suffix[0]])
    elif action == 'fit' and suffix == ['fusion']:
        fit_fusion(runtime, dataset, paths['cache'], paths['physical'], paths['gain'], paths['fusion'])
    elif action == 'predict' and len(suffix) == 1 and suffix[0] in METHODS:
        predict(runtime, dataset, suffix[0], paths, root / dataset / (suffix[0] + '-predictions'))
    elif action == 'score' and dataset == 'wisig' and len(suffix) == 1 and suffix[0] in METHODS:
        truth = Path(runtime['project']) / 'runs/20260927-phase1-baselines-final-clean-satellite-m5-r01/data'
        score(root / dataset / (suffix[0] + '-predictions'), dataset, suffix[0], truth,
              root / dataset / (suffix[0] + '-scores.json'))
    elif action == 'compare' and dataset == 'wisig' and not suffix:
        truth = Path(runtime['project']) / 'runs/20260927-phase1-baselines-final-clean-satellite-m5-r01/data'
        compare(root / dataset, dataset, truth, root / dataset / 'paired-comparison.json')
    else:
        raise ValueError('Unexpected worker')


def jobs():
    result = {}
    for side in DATASETS:
        result[f'prepare:{side}'] = ((), True)
        for method in ('dura', 'physical', 'gain'):
            result[f'fit:{side}:{method}'] = ((f'prepare:{side}',), True)
        result[f'fit:{side}:fusion'] = ((f'fit:{side}:physical', f'fit:{side}:gain'), True)
        for method in METHODS:
            result[f'predict:{side}:{method}'] = ((f'fit:{side}:{method}',), True)
            if side == 'wisig':
                result[f'score:{side}:{method}'] = ((f'predict:{side}:{method}',), False)
        if side == 'wisig':
            result['compare:wisig'] = (tuple(f'predict:wisig:{method}' for method in METHODS), False)
    return result


def inventory():
    def query(kind, fields):
        output = subprocess.check_output(['nvidia-smi', f'--query-{kind}={fields}',
                                          '--format=csv,noheader,nounits'], text=True)
        return [tuple(x.strip() for x in line.split(',')) for line in output.splitlines() if ',' in line]
    gpu = query('gpu', 'index,uuid,memory.free')
    contexts = query('compute-apps', 'gpu_uuid,pid')
    counts = Counter(uuid for uuid, _ in set(contexts))
    return {int(index): (int(free), counts[uuid]) for index, uuid, free in gpu}


def state_write(path, state):
    temporary = path.with_suffix('.tmp')
    write(temporary, state, exclusive=False)
    temporary.replace(path)


def dispatch(runtime, runtime_path):
    root = Path(runtime['run_root'])
    root.mkdir(exist_ok=False)
    for side in DATASETS:
        (root / side).mkdir()
    pending, complete, active, failed = jobs(), set(), {}, {}
    try:
        while pending or active:
            for name, (process, gpu) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                del active[name]
                if code:
                    failed[name] = code
                else:
                    complete.add(name)
            if failed and not active:
                raise RuntimeError(f'Worker failure; partial artifacts preserved: {failed}')
            ready = [name for name, (deps, _) in pending.items() if all(dep in complete for dep in deps)]
            inv = inventory() if ready and not failed else {}
            own = {gpu for _, gpu in active.values() if gpu is not None}
            available = [gpu for gpu in PRIORITY if gpu in inv and gpu not in own
                         and inv[gpu][0] >= 8192 and inv[gpu][1] == 0]
            for name in ready:
                gpu_job = pending[name][1]
                if gpu_job and not available:
                    continue
                gpu = available.pop(0) if gpu_job else None
                env = dict(os.environ, CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu),
                           OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
                command = [sys.executable, '-u', '-m', MODULE, 'worker', str(runtime_path), name]
                with (root / (name.replace(':', '-') + '.log')).open('x', encoding='utf-8') as log:
                    process = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL,
                                               stdout=log, stderr=subprocess.STDOUT)
                active[name] = (process, gpu)
                del pending[name]
            state_write(root / 'state.json', dict(status='RUNNING' if active else 'WAIT_ELIGIBLE_GPU',
                run_id=RUN, pending=list(pending), complete=sorted(complete), failures=failed,
                workers={name: dict(pid=proc.pid, gpu=gpu) for name, (proc, gpu) in active.items()}))
            if pending or active:
                time.sleep(15)
        state_write(root / 'state.json', dict(status='REMOTE_COMPLETE', run_id=RUN,
                    complete=sorted(complete), failures={}, workers={}))
    except Exception as error:
        state_write(root / 'state.json', dict(status='FAILED', run_id=RUN, error=str(error),
                    pending=list(pending), complete=sorted(complete), failures=failed,
                    workers={name: dict(pid=proc.pid, gpu=gpu) for name, (proc, gpu) in active.items()}))
        raise


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main import dura_real_gain_unified_branch_refit as base
    from experiments.pamf_lora_main.dura_real_gain_crossfit_screen import REFERENCE

    context = read(context)
    rt = {key: context[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    target = releases / '20261122-phase1-lora-full-aligned-data-r01-release/data/target'
    rt.update(run_id=RUN, runner=MODULE, code_commit=release_commit(repo),
              release_root=str(releases / (RUN + '-release')), run_root=str(runs / RUN),
              native_target_root=str(target), external_releases=[str(target),
                  str(releases / (base.FORMAL_PARENT + '-release')), str(runs / REFERENCE)])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for action in ('dispatch', 'worker'):
        child = commands.add_parser(action)
        child.add_argument('runtime', type=Path)
        if action == 'worker':
            child.add_argument('job')
    p = commands.add_parser('publish')
    for key in ('repo', 'output', 'context', 'ssh-config'):
        p.add_argument('--' + key, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    if action == 'publish':
        publish(**args)
    else:
        runtime_path = args.pop('runtime')
        runtime = read(runtime_path)
        if (runtime.get('run_id'), runtime.get('runner')) != (RUN, MODULE):
            raise ValueError('Unexpected runtime')
        if action == 'dispatch':
            dispatch(runtime, runtime_path)
        else:
            worker(runtime, **args)


if __name__ == '__main__':
    main()
