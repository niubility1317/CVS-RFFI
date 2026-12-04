"""Own, train and blind-predict the LoRa common-spectrogram matrix."""
import argparse
from collections import Counter, deque
import os
from pathlib import Path
import subprocess
import sys
import time

from . import cis_comparison_models as models
from . import cis_comparison_train as train
from . import cis_star_u_satellite
from . import ra_author_pl as base

RUN = '20261204-phase1-lora-cis-comparisons-pl-m18-r01'
PILOT = 2026092702
EXTRA = (2026092701, 2026092703)
SOURCE_FLOOR = .20


def _job(rt, kind, method=None, seed=None, gpu=None):
    root = Path(rt['run_root'])
    config = {key: rt[key] for key in ('run_id', 'run_root', 'code_commit', 'source_root',
              'satellite_root', 'ibrff_model_root', 'sdg_model_root', 'channel_code', 'cpu_workers')}
    if method is not None:
        config.update(method=method, seed=seed)
    if kind == 'predict':
        config['target_root'] = rt['target_root']
    name = f'{kind}-{method}-{seed}' if method is not None else kind
    cfg = root / 'configs' / f'{name}.json'
    base._write(cfg, config)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu),
               OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
    log = root / 'logs' / f'{name}.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('x', encoding='utf-8') as output:
        child = subprocess.Popen([sys.executable, '-u', '-m', rt['runner'], kind, str(cfg)],
                                 cwd=rt['release_root'], env=env, stdin=subprocess.DEVNULL,
                                 stdout=output, stderr=subprocess.STDOUT)
    print('CIS_JOB', kind, method, seed, 'PID', child.pid, 'GPU', gpu, flush=True)
    return child


def dispatch(rt):
    from .runner import available
    root = Path(rt['run_root'])
    if rt['run_id'] != RUN or root.name != RUN or root.parent.name != 'runs':
        raise ValueError('Unexpected immutable CIS run root')
    root.mkdir(parents=True, exist_ok=False)
    state = root / 'state.json'
    completed, failed, decisions = [], {}, {}
    pending = deque(('train', method, PILOT) for method in models.METHODS)
    active = {}
    source_failures = Counter()
    systemic_stop = False
    cache = None
    try:
        base._write(state, dict(status='SOURCE_SMOKE', completed=[]))
        if _job(rt, 'smoke').wait():
            raise RuntimeError('Real-source no-query checkpoint smoke failed')
        cache = _job(rt, 'cache-u')
        cache_ok = False
        while pending or active or (cache is not None and cache.poll() is None):
            if cache is not None and cache.poll() is not None:
                if cache.returncode:
                    failed['star_b-cache'] = f'worker exit {cache.returncode}'
                    pending = deque(job for job in pending if job[1] != 'star_b')
                else:
                    cache_ok = True
                cache = None
            for gpu, (child, job) in list(active.items()):
                code = child.poll()
                if code is None:
                    continue
                del active[gpu]
                kind, method, seed = job
                row = f'{method}-{seed}'
                if code:
                    failed[f'{kind}-{row}'] = f'worker exit {code}'
                    if kind == 'train':
                        log = root / 'logs' / f'{kind}-{row}.log'
                        lines = [line.strip() for line in log.read_text(encoding='utf-8', errors='replace')
                                 .splitlines() if line.strip()]
                        signature = lines[-1] if lines else f'worker exit {code}'
                        source_failures[signature] += 1
                        if source_failures[signature] >= 2:
                            systemic_stop = True
                            failed['systemic_stop'] = f'Two matching source failures: {signature}'
                            pending = deque(item for item in pending if item[0] == 'predict')
                    continue
                if kind == 'train':
                    frozen = base._read(root / 'F' / row / 'complete.json')
                    if seed == PILOT:
                        val = frozen['validation']
                        passed = val['accuracy'] >= SOURCE_FLOOR and not systemic_stop
                        decisions[method] = dict(pilot=seed, validation=val, threshold=SOURCE_FLOOR,
                                                 extra_seeds=list(EXTRA) if passed else [], target_reads=0)
                        base._write(root / 'source_decisions' / f'{method}.json', decisions[method])
                        if passed:
                            pending.extend(('train', method, extra) for extra in EXTRA)
                    pending.appendleft(('predict', method, seed))
                else:
                    completed.append(row)
                print('CIS_JOB_COMPLETE', kind, row, flush=True)
            gpus = [gpu for gpu in available(rt['allowed_gpus'],
                    max_compute_processes=rt['max_compute_processes'], min_free_mib=8192)
                    if gpu not in active]
            for gpu in gpus:
                if len(active) >= rt['max_workers'] or not pending:
                    break
                ready = next((job for job in pending if job[1] != 'star_b' or cache_ok), None)
                if ready is None:
                    break
                pending.remove(ready)
                kind, method, seed = ready
                active[gpu] = (_job(rt, kind, method, seed, gpu), ready)
            base._write(state, dict(status='RUNNING', completed=completed, failed=failed,
                        source_decisions=decisions, pending=list(pending),
                        active={str(gpu): dict(kind=job[0], method=job[1], seed=job[2], pid=proc.pid)
                                for gpu, (proc, job) in active.items()},
                        u_cache='RUNNING' if cache is not None else ('READY' if cache_ok else 'FAILED')),
                        update=True)
            time.sleep(20)
        base._write(state, dict(status='FINISHED' if not failed else 'PARTIAL_FAILED',
                    completed=completed, failed=failed, source_decisions=decisions,
                    target_truth_read=False), update=True)
    except Exception as error:
        base._write(state, dict(status='FAILED', error=str(error), completed=completed, failed=failed), update=True)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=('dispatch', 'smoke', 'cache-u', 'train', 'predict'))
    parser.add_argument('runtime', type=Path)
    args = parser.parse_args()
    config = base._read(args.runtime)
    {'dispatch': dispatch, 'smoke': train.smoke, 'cache-u': cis_star_u_satellite.build,
     'train': train.train, 'predict': train.predict}[args.kind](config)


if __name__ == '__main__':
    main()
